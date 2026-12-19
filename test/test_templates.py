"""The deployment templates against the code: the settings they set are the ones the code reads."""

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "\n".join(path.read_text() for path in (ROOT / "src" / "api").rglob("*.py"))
# Settings the code reads: os.environ.get("X"...), os.environ["X"] and the _env_* helpers in setting.py.
READ = set(re.findall(r"""(?:os\.environ(?:\.get)?\(|os\.environ\[|_env_\w+\()\s*["']([A-Z0-9_]+)["']""", SOURCE))
# Read by the Lambda Web Adapter, uvicorn's command line or the AWS SDK, not by the gateway.
RUNTIME = {"AWS_LWA_INVOKE_MODE", "AWS_LWA_READINESS_CHECK_PATH", "AWS_LWA_ASYNC_INIT", "PORT"}


class _Loader(yaml.SafeLoader):
    """Reads CloudFormation's short-form intrinsic functions (!Ref, !Sub, ...) as plain values."""


_Loader.add_multi_constructor(
    "!",
    lambda loader, suffix, node: (
        loader.construct_scalar(node)
        if isinstance(node, yaml.ScalarNode)
        else loader.construct_sequence(node)
        if isinstance(node, yaml.SequenceNode)
        else loader.construct_mapping(node)
    ),
)


def template(name: str) -> dict:
    return yaml.load((ROOT / "deployment" / name).read_text(), Loader=_Loader)  # noqa: S506 - SafeLoader subclass


def lambda_environment() -> dict:
    function = template("BedrockProxy.template")["Resources"]["ProxyApiHandler"]
    return function["Properties"]["Environment"]["Variables"]


def fargate_environment() -> dict:
    resources = template("BedrockProxyFargate.template")["Resources"]
    task = next(r for r in resources.values() if r["Type"] == "AWS::ECS::TaskDefinition")
    return {item["Name"]: item.get("Value") for item in task["Properties"]["ContainerDefinitions"][0]["Environment"]}


@pytest.mark.parametrize("environment", [lambda_environment, fargate_environment])
def test_every_variable_a_template_sets_is_read_by_the_code(environment):
    unknown = set(environment()) - READ - RUNTIME
    assert not unknown, f"set by the template but not read by the code: {sorted(unknown)}"


def test_the_lambda_routes_match_the_route_prefix():
    # The stage is "api" and only API_ROUTE_PREFIX/{proxy+} reaches the function.
    prefix = lambda_environment()["API_ROUTE_PREFIX"]
    resources = template("BedrockProxy.template")["Resources"]
    paths = resources["RestApi"]["Properties"]["Body"]["paths"]
    assert list(paths) == [f"{prefix}/{{proxy+}}"]
    base_url = template("BedrockProxy.template")["Outputs"]["APIBaseUrl"]["Value"]
    assert base_url.endswith(f"/api{prefix}")


def test_the_stream_error_filter_matches_the_log_line():
    # StreamErrors counts these lines; rewording the log would silently stop the alarm.
    resources = template("BedrockProxy.template")["Resources"]
    pattern = resources["StreamErrorMetricFilter"]["Properties"]["FilterPattern"].strip("'\"")
    assert f'logger.error("{pattern}' in SOURCE


def test_the_alarm_topic_takes_only_tls_and_the_alarms():
    resources = template("BedrockProxy.template")["Resources"]
    policy = resources["AlarmTopicPolicy"]["Properties"]
    assert policy["Topics"] == ["AlarmTopic"]
    statements = {s["Sid"]: s for s in policy["PolicyDocument"]["Statement"]}
    # Without the Allow, the replaced default policy would no longer let the alarms publish.
    assert statements["AllowCloudWatchAlarms"]["Principal"] == {"Service": "cloudwatch.amazonaws.com"}
    deny = statements["DenyInsecureTransport"]
    assert deny["Effect"] == "Deny" and deny["Condition"] == {"Bool": {"aws:SecureTransport": "false"}}
    # SNS rejects a topic policy with sns:* ("Policy statement action out of service scope").
    assert all("*" not in s["Action"] for s in statements.values())


def test_the_deployment_is_renamed_when_the_routes_change():
    # CloudFormation does not redeploy an unchanged Deployment, so an edited Body would not be
    # published. The Deployment's logical id ends in the Body hash, so a new Body needs a new name.
    # Only the Body is hashed: other RestApi properties that need a redeploy still need a manual rename.
    import hashlib
    import json

    resources = template("BedrockProxy.template")["Resources"]
    body = resources["RestApi"]["Properties"]["Body"]
    digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:12]
    deployments = [name for name, r in resources.items() if r["Type"] == "AWS::ApiGateway::Deployment"]
    assert deployments == [f"ApiDeployment{digest}"], (
        f"RestApi Body changed: rename the Deployment to ApiDeployment{digest}"
    )


def test_the_fargate_service_waits_for_the_listener_that_forwards_to_it():
    # ECS rejects a service whose target group no listener uses yet; with a certificate only
    # the HTTPS listener forwards, and DependsOn cannot name a conditional resource.
    resources = template("BedrockProxyFargate.template")["Resources"]
    service = next(r for r in resources.values() if r["Type"] == "AWS::ECS::Service")
    assert "ProxyALBHttpsListener" in str(service["Metadata"]["WaitsFor"])
    assert resources["ProxyALBHttpsListener"]["Condition"] == "HasCertificate"
