import os
from unittest import mock

import boto3
import botocore.client

# The api modules read their settings at import time, so the environment is fixed
# here, before any of them is imported. Variables exported in the developer's shell
# (an API key, an image url allowlist, ...) would otherwise change test results.
_GATEWAY_SETTINGS = (
    "ALLOWED_ORIGINS",
    "API_KEY",
    "API_KEY_SECRET_ARN",
    "API_ROUTE_PREFIX",
    "BILLING_SERVICES",
    "BILLING_TAG",
    "DEBUG",
    "ENABLE_APPLICATION_INFERENCE_PROFILES",
    "ENABLE_CROSS_REGION_INFERENCE",
    "ENABLE_IMAGE_URL_FETCH",
    "ENABLE_PROMPT_CACHING",
    "ENABLE_TOKEN_METRICS",
    "IMAGE_URL_ALLOWED_HOSTS",
    "IMAGE_URL_MAX_SIZE_MB",
    "PROMPT_CACHE_TTL",
    "TOKEN_METRICS_NAMESPACE",
)
for _name in _GATEWAY_SETTINGS:
    os.environ.pop(_name, None)
os.environ["API_KEY"] = "test-api-key"
os.environ["AWS_REGION"] = "us-west-2"

# No credentials from the developer's shell or files: a client created some other way than
# boto3.client below finds only these dummies, and any API call it makes fails.
for _name in ("AWS_PROFILE", "AWS_DEFAULT_PROFILE", "AWS_SESSION_TOKEN", "AWS_SECURITY_TOKEN"):
    os.environ.pop(_name, None)
os.environ["AWS_ACCESS_KEY_ID"] = "testing"
os.environ["AWS_SECRET_ACCESS_KEY"] = "testing"
os.environ["AWS_CONFIG_FILE"] = os.devnull
os.environ["AWS_SHARED_CREDENTIALS_FILE"] = os.devnull


def _no_aws(self, operation_name, api_params):
    raise RuntimeError(f"A test called AWS ({self.meta.service_model.service_name}.{operation_name})")


botocore.client.BaseClient._make_api_call = _no_aws

# The api modules create boto3 clients (at import or on first use). Replace them with mocks
# so the tests never reach AWS.
boto3.client = lambda *args, **kwargs: mock.MagicMock(
    name=f"boto3.client({args[0] if args else kwargs.get('service_name')})"
)
