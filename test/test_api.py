"""HTTP-level tests for the gateway routes, with Bedrock replaced by mocks."""

import io
import json
import time

import pytest
from botocore.exceptions import ClientError, ConnectionClosedError, EndpointConnectionError, ReadTimeoutError
from fastapi.testclient import TestClient

from api import metrics, setting
from api.app import app
from api.models import bedrock as bedrock_module
from api.models import catalog

AUTH = {"Authorization": "Bearer test-api-key"}
CHAT_MODEL = "global.anthropic.claude-sonnet-5-5"


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def runtime(monkeypatch):
    """A fresh mock of the bedrock-runtime client for each test."""
    fake = bedrock_module.bedrock_runtime.__class__()
    monkeypatch.setattr(bedrock_module, "bedrock_runtime", fake)
    monkeypatch.setattr(catalog, "bedrock_model_list", {CHAT_MODEL: {"modalities": ["TEXT", "IMAGE"]}})
    return fake


def client_error(code, message="boom"):
    return ClientError({"Error": {"Code": code, "Message": message}}, "Converse")


def converse_result(content, stop_reason="end_turn"):
    return {
        "output": {"message": {"role": "assistant", "content": content}},
        "usage": {"inputTokens": 3, "outputTokens": 2, "totalTokens": 5},
        "stopReason": stop_reason,
    }


def invoke_result(body, headers=None):
    return {"body": io.BytesIO(json.dumps(body).encode()), "ResponseMetadata": {"HTTPHeaders": headers or {}}}


def chat(client, **body):
    body.setdefault("model", CHAT_MODEL)
    body.setdefault("messages", [{"role": "user", "content": "hi"}])
    return client.post("/api/v1/chat/completions", json=body, headers=AUTH)


def embed(client, **body):
    return client.post("/api/v1/embeddings", json=body, headers=AUTH)


# --- auth and request validation -------------------------------------------------


@pytest.mark.parametrize(
    "method,path",
    [
        ("get", "/api/v1/models"),
        ("post", "/api/v1/chat/completions"),
        ("post", "/api/v1/embeddings"),
        ("get", "/api/v1/billing/bedrock?start=2026-11-01&end=2026-12-01"),
    ],
)
@pytest.mark.parametrize("headers", [{"Authorization": "Bearer wrong"}, {}])
def test_every_api_route_requires_the_key(client, method, path, headers):
    response = getattr(client, method)(path, headers=headers)
    assert response.status_code == 401
    assert response.json()["error"]["type"] == "authentication_error"


def test_health_check_needs_no_key(client):
    # The Lambda Web Adapter readiness check calls /health without credentials.
    assert client.get("/health").status_code == 200


def test_errors_use_the_openai_format(client):
    response = client.get("/api/v1/models", headers={"Authorization": "Bearer wrong"})
    assert response.json() == {"error": {"message": "Invalid API Key", "type": "authentication_error", "code": None}}


def test_validation_error_is_json_without_internals(client):
    response = embed(client, model="amazon.titan-embed-text-v2:0")
    assert response.status_code == 400
    assert "input" in response.json()["error"]["message"]
    assert "Traceback" not in response.text and "File " not in response.text


# --- models ------------------------------------------------------------------------


def test_unknown_model_is_not_found(client, monkeypatch):
    monkeypatch.setattr(catalog, "bedrock_model_list", {CHAT_MODEL: {"modalities": ["TEXT"]}})
    monkeypatch.setattr(catalog, "_refreshed_at", time.monotonic())
    assert client.get("/api/v1/models/no-such-model", headers=AUTH).status_code == 404
    assert client.get(f"/api/v1/models/{CHAT_MODEL}", headers=AUTH).status_code == 200


def test_model_lookup_accepts_arn_ids(client, monkeypatch):
    arn = "arn:aws:bedrock:ap-northeast-2:123456789012:application-inference-profile/abc"
    monkeypatch.setattr(catalog, "bedrock_model_list", {arn: {"modalities": ["TEXT"]}})
    assert client.get(f"/api/v1/models/{arn}", headers=AUTH).status_code == 200


@pytest.fixture
def failing_listing(monkeypatch):
    failing = catalog.bedrock_client.__class__()
    failing.list_foundation_models.side_effect = client_error("ThrottlingException")
    monkeypatch.setattr(catalog, "bedrock_client", failing)
    monkeypatch.setattr(catalog, "_refreshed_at", float("-inf"))
    monkeypatch.setattr(catalog, "_failed_at", float("-inf"))
    return failing


def test_failed_refresh_keeps_the_previous_model_list(monkeypatch, failing_listing):
    previous = {CHAT_MODEL: {"modalities": ["TEXT"]}}
    monkeypatch.setattr(catalog, "bedrock_model_list", previous)
    assert catalog.refresh(force=True) is False
    assert catalog.bedrock_model_list is previous
    # The next attempt waits for the interval rather than listing on every request.
    assert catalog.refresh() is False
    assert failing_listing.list_foundation_models.call_count == 1


def test_failed_first_listing_is_a_503_not_an_empty_list(client, monkeypatch, failing_listing):
    monkeypatch.setattr(catalog, "bedrock_model_list", {})
    response = client.get("/api/v1/models", headers=AUTH)
    assert response.status_code == 503
    assert response.json()["error"]["type"] == "api_error"
    # Within the backoff the next request gets the 503 without listing again.
    assert client.get("/api/v1/models", headers=AUTH).status_code == 503
    assert failing_listing.list_foundation_models.call_count == 1


# --- chat: error mapping -----------------------------------------------------------


def test_access_denied_does_not_leak_account_details(client, runtime):
    runtime.converse.side_effect = client_error(
        "AccessDeniedException", "arn:aws:sts::123456789012:assumed-role/X is not authorized"
    )
    response = chat(client)
    assert response.status_code == 403
    assert "123456789012" not in response.text


def test_validation_error_message_is_passed_through(client, runtime):
    runtime.converse.side_effect = client_error("ValidationException", "max_tokens is too large")
    response = chat(client)
    assert response.status_code == 400
    assert "max_tokens is too large" in response.json()["error"]["message"]


def test_stream_request_errors_return_a_status_code(client, runtime):
    runtime.converse_stream.side_effect = client_error("ValidationException", "bad request")
    response = chat(client, stream=True)
    assert response.status_code == 400


def test_mid_stream_error_is_reported_as_an_event(client, runtime):
    def events():
        yield {"messageStart": {"role": "assistant"}}
        raise client_error("throttlingException", "slow down")

    runtime.converse_stream.return_value = {"stream": events()}
    response = chat(client, stream=True)
    assert response.status_code == 200
    error = json.loads(response.text.split("data: ")[2])["error"]
    assert "slow down" in error["message"] and error["type"] == "rate_limit_error"


@pytest.mark.parametrize("arguments", ["{not json", "[1"])
def test_invalid_tool_call_arguments_are_a_client_error(client, runtime, arguments):
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "f", "arguments": arguments}}],
        },
        {"role": "tool", "tool_call_id": "t1", "content": "ok"},
    ]
    assert chat(client, messages=messages).status_code == 400


def test_prompt_caching_flag_with_wrong_shape_is_ignored(client, runtime):
    runtime.converse.return_value = converse_result([{"text": "ok"}])
    response = chat(
        client,
        messages=[{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}],
        extra_body={"prompt_caching": True},
    )
    assert response.status_code == 200
    assert cache_points(sent_args(runtime)) == (0, 0)


# --- chat: request conversion ------------------------------------------------------

TOOL = {"type": "function", "function": {"name": "get_time"}}


def sent_args(runtime):
    return runtime.converse.call_args.kwargs


def test_tool_without_description_or_parameters_is_accepted(client, runtime):
    runtime.converse.return_value = converse_result([{"text": "ok"}])
    assert chat(client, tools=[TOOL]).status_code == 200
    spec = sent_args(runtime)["toolConfig"]["tools"][0]["toolSpec"]
    assert "description" not in spec
    assert spec["inputSchema"] == {"json": {"type": "object", "properties": {}}}


def test_tool_choice_none_leaves_tools_out(client, runtime):
    runtime.converse.return_value = converse_result([{"text": "ok"}])
    chat(client, tools=[TOOL], tool_choice="none")
    assert "toolConfig" not in sent_args(runtime)


def test_tool_choice_none_keeps_tools_when_history_uses_them(client, runtime):
    runtime.converse.return_value = converse_result([{"text": "ok"}])
    messages = [
        {"role": "user", "content": "time?"},
        {
            "role": "assistant",
            "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "get_time", "arguments": ""}}],
        },
        {"role": "tool", "tool_call_id": "t1", "content": "noon"},
    ]
    chat(client, messages=messages, tools=[TOOL], tool_choice="none")
    tool_config = sent_args(runtime)["toolConfig"]
    assert "toolChoice" not in tool_config


def test_system_message_may_be_a_list_of_text_parts(client, runtime):
    runtime.converse.return_value = converse_result([{"text": "ok"}])
    messages = [
        {"role": "system", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
        {"role": "user", "content": "hi"},
    ]
    assert chat(client, messages=messages).status_code == 200
    assert sent_args(runtime)["system"][0] == {"text": "a\nb"}


def test_high_budget_ratio():
    assert bedrock_module.BedrockModel()._calc_budget_tokens(10_000, "high") == 8_000


# --- chat: response conversion -----------------------------------------------------


def test_all_text_blocks_and_tool_calls_are_returned(client, runtime):
    runtime.converse.return_value = converse_result(
        [
            {"text": "Let me "},
            {"text": "check."},
            {"toolUse": {"toolUseId": "t1", "name": "get_time", "input": {}}},
        ],
        stop_reason="tool_use",
    )
    message = chat(client, tools=[TOOL]).json()["choices"][0]["message"]
    assert message["content"] == "Let me check."
    assert message["tool_calls"][0]["function"]["name"] == "get_time"


def stream_chunks(client, runtime, events):
    runtime.converse_stream.return_value = {"stream": iter(events)}
    lines = [line[6:] for line in chat(client, stream=True).text.splitlines() if line.startswith("data: ")]
    return [json.loads(line) for line in lines if line != "[DONE]"]


def test_stream_tool_call_indexes_count_tool_calls_only(client, runtime):
    def tool_start(block, tool_id):
        return {
            "contentBlockStart": {"contentBlockIndex": block, "start": {"toolUse": {"toolUseId": tool_id, "name": "f"}}}
        }

    def tool_delta(block):
        return {"contentBlockDelta": {"contentBlockIndex": block, "delta": {"toolUse": {"input": "{}"}}}}

    chunks = stream_chunks(
        client,
        runtime,
        [
            {"messageStart": {"role": "assistant"}},
            tool_start(0, "a"),
            tool_delta(0),
            tool_start(1, "b"),
            tool_delta(1),
            {"messageStop": {"stopReason": "tool_use"}},
        ],
    )
    indexes = [
        c["choices"][0]["delta"]["tool_calls"][0]["index"] for c in chunks if c["choices"][0]["delta"].get("tool_calls")
    ]
    assert indexes == [0, 0, 1, 1]


def test_stream_tool_call_without_arguments_ends_with_an_empty_object(client, runtime):
    # Bedrock streams a call to a tool without parameters as empty input only.
    chunks = stream_chunks(
        client,
        runtime,
        [
            {"messageStart": {"role": "assistant"}},
            {"contentBlockStart": {"contentBlockIndex": 0, "start": {"toolUse": {"toolUseId": "a", "name": "ctx"}}}},
            {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"toolUse": {"input": ""}}}},
            {"contentBlockStop": {"contentBlockIndex": 0}},
            {"contentBlockStart": {"contentBlockIndex": 1, "start": {"toolUse": {"toolUseId": "b", "name": "f"}}}},
            {"contentBlockDelta": {"contentBlockIndex": 1, "delta": {"toolUse": {"input": '{"x": 1}'}}}},
            {"contentBlockStop": {"contentBlockIndex": 1}},
            {"messageStop": {"stopReason": "tool_use"}},
        ],
    )
    args: dict[int, str] = {}
    for c in chunks:
        for call in c["choices"][0]["delta"].get("tool_calls") or []:
            args[call["index"]] = args.get(call["index"], "") + (call["function"].get("arguments") or "")
    assert args == {0: "{}", 1: '{"x": 1}'}
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"


def test_stream_keeps_finish_reason_when_reasoning_is_open(client, runtime):
    chunks = stream_chunks(
        client,
        runtime,
        [
            {"messageStart": {"role": "assistant"}},
            {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"reasoningContent": {"text": "hmm"}}}},
            {"messageStop": {"stopReason": "max_tokens"}},
        ],
    )
    last = chunks[-1]["choices"][0]
    assert last["finish_reason"] == "length"
    assert last["delta"]["content"] == "</think>"


def test_stream_closes_reasoning_before_a_tool_call(client, runtime):
    chunks = stream_chunks(
        client,
        runtime,
        [
            {"messageStart": {"role": "assistant"}},
            {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"reasoningContent": {"text": "plan"}}}},
            {"contentBlockStart": {"contentBlockIndex": 1, "start": {"toolUse": {"toolUseId": "a", "name": "f"}}}},
            {"messageStop": {"stopReason": "tool_use"}},
        ],
    )
    text = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks)
    assert text == "<think>plan</think>"
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"


# --- embeddings --------------------------------------------------------------------

TITAN_V2 = "amazon.titan-embed-text-v2:0"


def titan_response(*_args, **_kwargs):
    return invoke_result({"embedding": [0.1, 0.2], "inputTextTokenCount": 2})


@pytest.mark.parametrize(
    "value,expected_count",
    [("a", 1), (["a", "b"], 2), ([1, 2, 3], 1), ([[1, 2], [3]], 2)],
)
def test_titan_accepts_every_openai_input_form(client, runtime, value, expected_count):
    runtime.invoke_model.side_effect = titan_response
    response = embed(client, model=TITAN_V2, input=value)
    assert response.status_code == 200
    assert len(response.json()["data"]) == expected_count


@pytest.mark.parametrize("value", [[], [1, "a"], [["a"]], [999999999], [[100300]], [-1]])
def test_invalid_embedding_input_is_a_client_error(client, runtime, value):
    runtime.invoke_model.side_effect = titan_response
    assert embed(client, model=TITAN_V2, input=value).status_code == 400


def test_titan_v2_passes_dimensions(client, runtime):
    runtime.invoke_model.side_effect = titan_response
    assert embed(client, model=TITAN_V2, input="a", dimensions=256).status_code == 200
    assert json.loads(runtime.invoke_model.call_args.kwargs["body"])["dimensions"] == 256
    assert embed(client, model=TITAN_V2, input="a", dimensions=300).status_code == 400
    assert embed(client, model="amazon.titan-embed-text-v1", input="a", dimensions=256).status_code == 400


def test_cohere_splits_large_batches_and_reports_usage(client, runtime):
    def cohere_response(body, **_kwargs):
        texts = json.loads(body)["texts"]
        return invoke_result(
            {"embeddings": [[0.1]] * len(texts)}, {"x-amzn-bedrock-input-token-count": str(len(texts))}
        )

    runtime.invoke_model.side_effect = cohere_response
    response = embed(client, model="cohere.embed-multilingual-v3", input=["t"] * 100)
    assert response.status_code == 200
    assert [len(json.loads(c.kwargs["body"])["texts"]) for c in runtime.invoke_model.call_args_list] == [96, 4]
    body = response.json()
    assert [item["index"] for item in body["data"]] == list(range(100))
    assert body["usage"]["prompt_tokens"] == 100


def test_cohere_rejects_dimensions(client, runtime):
    assert embed(client, model="cohere.embed-multilingual-v3", input="a", dimensions=256).status_code == 400


# --- settings ----------------------------------------------------------------------


@pytest.mark.parametrize("value,expected", [("true", True), ("1", True), ("FALSE", False), ("0", False), ("", True)])
def test_flags_are_parsed_strictly(monkeypatch, value, expected):
    monkeypatch.setenv("SOME_FLAG", value)
    assert setting._env_flag("SOME_FLAG", True) is expected


@pytest.mark.parametrize("value", ["maybe", "ture"])
def test_unknown_flag_values_fail_fast(monkeypatch, value):
    monkeypatch.setenv("SOME_FLAG", value)
    with pytest.raises(RuntimeError):
        setting._env_flag("SOME_FLAG", False)


@pytest.mark.parametrize("value", ["10MB", "0", "-1"])
def test_invalid_size_setting_fails_fast(monkeypatch, value):
    monkeypatch.setenv("SOME_SIZE", value)
    with pytest.raises(RuntimeError):
        setting._env_positive_int("SOME_SIZE", 10)


def test_too_many_remote_images_are_rejected_before_fetching(client, runtime, monkeypatch):
    monkeypatch.setattr(bedrock_module, "parse_image_url", lambda url: (_ for _ in ()).throw(AssertionError("fetched")))
    images = [{"type": "image_url", "image_url": {"url": f"https://example.com/{i}.png"}} for i in range(21)]
    response = chat(client, messages=[{"role": "user", "content": images}])
    assert response.status_code == 400


@pytest.mark.parametrize(
    "model,expected", [("global.anthropic.claude-sonnet-5-5", "auto"), ("global.anthropic.claude-haiku-5-5", "any")]
)
def test_forced_tool_choice_falls_back_where_unsupported(client, runtime, monkeypatch, model, expected):
    monkeypatch.setitem(catalog.bedrock_model_list, model, {"modalities": ["TEXT"]})
    runtime.converse.return_value = converse_result([{"text": "ok"}])
    assert chat(client, model=model, tools=[TOOL], tool_choice="required").status_code == 200
    assert list(sent_args(runtime)["toolConfig"]["toolChoice"]) == [expected]


def test_cohere_v4_through_an_inference_profile(client, runtime):
    def cohere_v4_response(body, modelId, **_kwargs):
        request = json.loads(body)
        assert modelId == "global.cohere.embed-v4:0"
        assert request["embedding_types"] == ["float"] and request["output_dimension"] == 256
        return invoke_result({"embeddings": {"float": [[0.1] * 256] * len(request["texts"])}})

    runtime.invoke_model.side_effect = cohere_v4_response
    response = embed(client, model="global.cohere.embed-v4:0", input=["a", "b"], dimensions=256)
    assert response.status_code == 200
    assert [len(item["embedding"]) for item in response.json()["data"]] == [256, 256]


# --- model list -----------------------------------------------------------------------


@pytest.fixture
def listing(monkeypatch):
    """Count model listings; the list holds CHAT_MODEL and a profile of Opus 5.5."""
    calls = []

    def fake_listing():
        calls.append(1)
        models = {CHAT_MODEL: {"modalities": ["TEXT"]}, APP_PROFILE: {"modalities": ["TEXT"]}}
        for model_id in (GPT_PROFILE, GPT_MODEL, "us.openai.gpt-6.1-sol"):
            models[model_id] = {"modalities": ["TEXT"]}
        profiles = {
            APP_PROFILE: "anthropic.claude-opus-5-5",
            GPT_PROFILE: GPT_MODEL,
            "us.openai.gpt-6.1-sol": GPT_MODEL,
            CHAT_MODEL: "anthropic.claude-sonnet-5-5",
        }
        return models, profiles

    monkeypatch.setattr(catalog, "list_bedrock_models", fake_listing)
    monkeypatch.setattr(catalog, "bedrock_model_list", {})
    monkeypatch.setattr(catalog, "profile_models", {})
    monkeypatch.setattr(catalog, "_refreshed_at", float("-inf"))
    return calls


APP_PROFILE = "arn:aws:bedrock:ap-northeast-2:123456789012:application-inference-profile/app"
GPT_MODEL = "openai.gpt-6.1-sol"
GPT_PROFILE = "global.openai.gpt-6.1-sol"


def test_text_chat_does_not_list_models(client, runtime, listing):
    # Listing costs a second of the cold start; Bedrock rejects unknown ids by itself.
    runtime.converse.return_value = converse_result([{"text": "ok"}])
    assert chat(client, model="global.anthropic.claude-opus-6").status_code == 200
    assert listing == []


def test_application_profile_rules_load_the_list_once(client, runtime, listing):
    runtime.converse.return_value = converse_result([{"text": "ok"}])
    assert chat(client, model=APP_PROFILE, temperature=0.5).status_code == 200
    assert chat(client, model=APP_PROFILE).status_code == 200
    assert listing == [1]
    # The profile resolved to Opus 5.5, which takes no temperature.
    assert "temperature" not in runtime.converse.call_args_list[0].kwargs["inferenceConfig"]


def test_a_disabled_profile_type_is_enforced_with_a_rate_limited_list(client, runtime, listing, monkeypatch):
    monkeypatch.setattr(bedrock_module, "ENABLE_APPLICATION_INFERENCE_PROFILES", False)
    runtime.converse.return_value = converse_result([{"text": "ok"}])
    assert chat(client, model=CHAT_MODEL).status_code == 200
    assert chat(client, model="no-such-model").status_code == 400
    # The second miss within the interval does not list again.
    assert listing == [1]


def test_get_model_loads_the_list_on_demand(client, listing):
    assert client.get(f"/api/v1/models/{APP_PROFILE}", headers=AUTH).status_code == 200
    assert client.get("/api/v1/models/no-such-model", headers=AUTH).status_code == 404
    assert listing == [1]


def test_an_image_loads_the_list_once_for_the_modality_check(client, runtime, listing):
    runtime.converse.return_value = converse_result([{"text": "ok"}])
    image = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": PNG}}]}
    # CHAT_MODEL is listed as text only, so the image is refused before Bedrock is called.
    assert chat(client, messages=[image]).status_code == 400
    assert chat(client, messages=[image]).status_code == 400
    assert listing == [1]
    runtime.converse.assert_not_called()


@pytest.mark.parametrize("model", ["global.openai.gpt-6.1-sol", "global.xai.grok-4.7"])
def test_gpt_and_grok_get_reasoning_config_and_no_sampling(client, runtime, model):
    runtime.converse.return_value = converse_result([{"text": "ok"}])
    assert chat(client, model=model, temperature=0.2, top_p=0.9, reasoning_effort="high").status_code == 200
    kwargs = runtime.converse.call_args.kwargs
    assert kwargs["additionalModelRequestFields"] == {"reasoning_config": "high"}
    assert "temperature" not in kwargs["inferenceConfig"] and "topP" not in kwargs["inferenceConfig"]


def test_unknown_routes_and_methods_use_the_openai_error_format(client):
    response = client.get("/api/v1/nowhere", headers=AUTH)
    assert response.status_code == 404 and response.json()["error"]["type"] == "not_found_error"
    response = client.delete("/api/v1/chat/completions", headers=AUTH)
    assert response.status_code == 405 and response.json()["error"]["type"] == "api_error"


def test_unhandled_errors_use_the_openai_error_format(runtime, monkeypatch):
    monkeypatch.setattr(bedrock_module.BedrockModel, "validate", lambda self, request: 1 / 0)
    response = chat(TestClient(app, raise_server_exceptions=False))
    assert response.status_code == 500
    assert response.json() == {"error": {"message": "Internal server error", "type": "api_error", "code": None}}


def test_model_discovery_maps_profiles_to_models(monkeypatch):
    fake = catalog.bedrock_client.__class__()
    profiles = {
        "SYSTEM_DEFINED": [
            {
                "inferenceProfileId": "global.anthropic.claude-opus-5-5",
                "models": [{"modelArn": "arn:aws:bedrock:::foundation-model/anthropic.claude-opus-5-5"}],
            }
        ],
        "APPLICATION": [
            {
                "inferenceProfileArn": "arn:aws:bedrock:ap-northeast-2:123456789012:application-inference-profile/app",
                "models": [{"modelArn": "arn:aws:bedrock:::foundation-model/anthropic.claude-opus-5-5"}],
            }
        ],
    }
    fake.get_paginator.return_value.paginate.side_effect = lambda typeEquals, **_: [
        {"inferenceProfileSummaries": profiles[typeEquals]}
    ]

    def model(model_id, status="ACTIVE", streaming=True, inference=("ON_DEMAND",)):
        return {
            "modelId": model_id,
            "responseStreamingSupported": streaming,
            "modelLifecycle": {"status": status},
            "inferenceTypesSupported": list(inference),
            "inputModalities": ["TEXT", "IMAGE"],
        }

    fake.list_foundation_models.return_value = {
        "modelSummaries": [
            model("anthropic.claude-opus-5-5", inference=("INFERENCE_PROFILE",)),
            model("amazon.nova-pro-v1:0"),
            model("anthropic.claude-v2", status="RETIRED"),
            model("cohere.rerank-v3-5:0", streaming=False),
        ]
    }
    monkeypatch.setattr(catalog, "bedrock_client", fake)

    models, profiles = catalog.list_bedrock_models()

    assert sorted(models) == [
        "amazon.nova-pro-v1:0",
        "arn:aws:bedrock:ap-northeast-2:123456789012:application-inference-profile/app",
        "global.anthropic.claude-opus-5-5",
    ]
    assert profiles["global.anthropic.claude-opus-5-5"] == "anthropic.claude-opus-5-5"


def test_a_model_name_without_its_provider_resolves_to_the_global_profile(client, runtime, listing):
    # Bedrock rejects the bare name; the gateway finds it in the list and calls the listed id.
    runtime.converse.side_effect = [
        client_error("ValidationException", "The provided model identifier is invalid."),
        converse_result([{"text": "ok"}]),
    ]
    response = chat(client, model="gpt-6.1-sol", temperature=0.5)
    assert response.status_code == 200
    assert response.json()["model"] == GPT_PROFILE
    sent = runtime.converse.call_args_list[1].kwargs
    # The rules are those of the resolved model: GPT takes no temperature.
    assert sent["modelId"] == GPT_PROFILE and "temperature" not in sent["inferenceConfig"]
    assert listing == [1]


def test_a_streamed_model_name_is_resolved_too(client, runtime, listing):
    runtime.converse_stream.side_effect = [
        client_error("ValidationException", "The provided model identifier is invalid."),
        {"stream": iter([{"messageStop": {"stopReason": "end_turn"}}])},
    ]
    assert chat(client, model="gpt-6.1-sol", stream=True).status_code == 200
    assert runtime.converse_stream.call_args_list[1].kwargs["modelId"] == GPT_PROFILE


def test_a_model_name_with_an_image_is_resolved_before_the_call(client, runtime, listing, monkeypatch):
    runtime.converse.return_value = converse_result([{"text": "ok"}])
    image = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": PNG}}]}
    original = catalog.list_bedrock_models

    def with_images():
        models, profiles = original()
        models[GPT_PROFILE] = {"modalities": ["TEXT", "IMAGE"]}
        return models, profiles

    monkeypatch.setattr(catalog, "list_bedrock_models", with_images)
    assert chat(client, model="gpt-6.1-sol", messages=[image]).status_code == 200
    assert runtime.converse.call_count == 1 and sent_args(runtime)["modelId"] == GPT_PROFILE


def test_an_unknown_model_name_keeps_the_bedrock_error_and_a_listed_one_is_not_retried(client, runtime, listing):
    runtime.converse.side_effect = client_error("ValidationException", "The provided model identifier is invalid.")
    assert chat(client, model="gpt-4o").status_code == 400
    assert chat(client, model=CHAT_MODEL).status_code == 400
    assert runtime.converse.call_count == 2


def test_a_model_name_resolves_up_front_when_a_profile_type_is_disabled(client, runtime, listing, monkeypatch):
    monkeypatch.setattr(bedrock_module, "ENABLE_APPLICATION_INFERENCE_PROFILES", False)
    runtime.converse.return_value = converse_result([{"text": "ok"}])
    assert chat(client, model="gpt-6.1-sol").json()["model"] == GPT_PROFILE
    assert runtime.converse.call_count == 1


@pytest.mark.parametrize(
    "flag,kept",
    [("ENABLE_CROSS_REGION_INFERENCE", "APPLICATION"), ("ENABLE_APPLICATION_INFERENCE_PROFILES", "SYSTEM_DEFINED")],
)
def test_a_disabled_profile_type_is_not_listed(monkeypatch, flag, kept):
    fake = catalog.bedrock_client.__class__()
    asked = []
    fake.get_paginator.return_value.paginate.side_effect = lambda typeEquals, **_: asked.append(typeEquals) or []
    fake.list_foundation_models.return_value = {"modelSummaries": []}
    monkeypatch.setattr(catalog, "bedrock_client", fake)
    monkeypatch.setattr(catalog, flag, False)
    catalog.list_bedrock_models()
    assert asked == [kept]


def test_openai_embedding_model_names_are_rejected(client, runtime):
    # No Bedrock model is the same as text-embedding-3-small; another one would change the vectors.
    response = embed(client, model="text-embedding-3-small", input="a")
    assert response.status_code == 400
    runtime.invoke_model.assert_not_called()


def test_model_is_required(client):
    response = client.post(
        "/api/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]}, headers=AUTH
    )
    assert response.status_code == 400


def test_n_greater_than_one_is_rejected(client, runtime):
    assert chat(client, n=2).status_code == 400


# --- prompt caching ----------------------------------------------------------------

SYSTEM_AND_USER = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}]


def cache_points(args):
    system = [block for block in args["system"] if "cachePoint" in block]
    messages = [block for message in args["messages"] for block in message["content"] if "cachePoint" in block]
    return len(system), len(messages)


@pytest.mark.parametrize(
    "model,enabled,extra_body,expected",
    [
        (CHAT_MODEL, True, None, (1, 1)),
        (CHAT_MODEL, False, None, (0, 0)),
        (CHAT_MODEL, False, {"prompt_caching": {"system": True}}, (1, 0)),
        (CHAT_MODEL, True, {"prompt_caching": {"messages": False}}, (1, 0)),
        # Claude 3 Haiku rejects cache points, so none are added even when enabled.
        ("apac.anthropic.claude-3-haiku-20240307-v1:0", True, None, (0, 0)),
        # GPT-6 and later take cache points; GPT-5 rejects them.
        ("global.openai.gpt-6.2-sol", True, None, (1, 1)),
        ("global.openai.gpt-5.5", True, None, (0, 0)),
    ],
)
def test_cache_points_follow_settings_and_model_support(
    client, runtime, monkeypatch, model, enabled, extra_body, expected
):
    monkeypatch.setattr(bedrock_module, "ENABLE_PROMPT_CACHING", enabled)
    monkeypatch.setitem(catalog.bedrock_model_list, model, {"modalities": ["TEXT"]})
    runtime.converse.return_value = converse_result([{"text": "ok"}])
    assert chat(client, model=model, messages=SYSTEM_AND_USER, extra_body=extra_body).status_code == 200
    assert cache_points(sent_args(runtime)) == expected


TOOL_TURN = [
    {"role": "user", "content": "weather in Seoul?"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}],
    },
    {"role": "tool", "tool_call_id": "call_1", "content": "Sunny"},
]


@pytest.mark.parametrize(
    "model,point_after",
    [
        # Bedrock, 2026-12: GPT-6 and Nova reject a cache point right after a tool result.
        ("global.openai.gpt-6.2-sol", "text"),
        ("apac.amazon.nova-lite-v1:0", "text"),
        ("global.anthropic.claude-haiku-5-5", "toolResult"),
    ],
)
def test_cache_point_after_a_tool_result_only_where_the_model_takes_it(
    client, runtime, monkeypatch, model, point_after
):
    monkeypatch.setattr(bedrock_module, "ENABLE_PROMPT_CACHING", True)
    runtime.converse.return_value = converse_result([{"text": "ok"}])
    assert chat(client, model=model, messages=TOOL_TURN).status_code == 200
    messages = sent_args(runtime)["messages"]
    marked = [m for m in messages if "cachePoint" in m["content"][-1]]
    assert len(marked) == 1
    assert point_after in marked[0]["content"][-2]


def test_client_cache_mark_on_a_tool_result_is_dropped_where_the_model_rejects_it(client, runtime, monkeypatch):
    monkeypatch.setattr(bedrock_module, "ENABLE_PROMPT_CACHING", True)
    runtime.converse.return_value = converse_result([{"text": "ok"}])
    marked_tool = {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": [{"type": "text", "text": "Sunny", "cache_control": {"type": "ephemeral"}}],
    }
    for model, expected in [("global.openai.gpt-6.2-sol", 0), ("global.anthropic.claude-haiku-5-5", 1)]:
        assert chat(client, model=model, messages=[*TOOL_TURN[:2], marked_tool]).status_code == 200
        assert cache_points(sent_args(runtime))[1] == expected


# --- message conversion ------------------------------------------------------------


def test_empty_text_blocks_are_left_out(client, runtime):
    runtime.converse.return_value = converse_result([{"text": "ok"}])
    messages = [
        {"role": "system", "content": ""},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [{"type": "text", "text": ""}]},
        {"role": "assistant", "content": ""},
        {"role": "user", "content": [{"type": "text", "text": ""}, {"type": "text", "text": "again"}]},
    ]
    assert chat(client, messages=messages).status_code == 200
    args = sent_args(runtime)
    assert args["system"] == []
    assert [m["role"] for m in args["messages"]] == ["user"]
    assert args["messages"][0]["content"] == [{"text": "hi"}, {"text": "again"}]


def test_blank_user_turn_is_rejected_rather_than_dropped(client, runtime):
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "yo"},
        {"role": "user", "content": [{"type": "text", "text": " "}]},
    ]
    assert chat(client, messages=messages).status_code == 400


PNG = "data:image/png;base64,iVBORw0KGgo="


def tool_turn(content):
    return [
        {"role": "user", "content": "look"},
        {
            "role": "assistant",
            "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "t1", "content": content},
    ]


def test_remote_images_in_tool_results_count_toward_the_cap(client, runtime, monkeypatch):
    monkeypatch.setattr(bedrock_module, "parse_image_url", lambda url: (_ for _ in ()).throw(AssertionError("fetched")))
    images = [{"type": "image_url", "image_url": {"url": f"https://example.com/{i}.png"}} for i in range(21)]
    assert chat(client, messages=tool_turn(images), tools=[TOOL]).status_code == 400


def test_malformed_tool_result_image_is_a_client_error(client, runtime):
    assert chat(client, messages=tool_turn([{"type": "image_url", "image_url": {}}]), tools=[TOOL]).status_code == 400


def test_tool_results_keep_text_and_images(client, runtime):
    runtime.converse.return_value = converse_result([{"text": "ok"}])
    messages = [
        {"role": "user", "content": "look"},
        {
            "role": "assistant",
            "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
        },
        {
            "role": "tool",
            "tool_call_id": "t1",
            "content": [{"type": "text", "text": '{"a": 1}'}, {"type": "image_url", "image_url": {"url": PNG}}],
        },
    ]
    assert chat(client, messages=messages, tools=[TOOL]).status_code == 200
    result = sent_args(runtime)["messages"][-1]["content"][0]["toolResult"]["content"]
    assert result[0] == {"text": '{"a": 1}'}
    assert result[1]["image"]["format"] == "png"


def test_images_in_chat_are_sent_as_image_blocks(client, runtime, monkeypatch):
    runtime.converse.return_value = converse_result([{"text": "ok"}])
    content = [{"type": "text", "text": "what?"}, {"type": "image_url", "image_url": {"url": PNG}}]
    assert chat(client, messages=[{"role": "user", "content": content}]).status_code == 200
    assert sent_args(runtime)["messages"][0]["content"][1]["image"]["format"] == "png"

    monkeypatch.setitem(catalog.bedrock_model_list, CHAT_MODEL, {"modalities": ["TEXT"]})
    assert chat(client, messages=[{"role": "user", "content": content}]).status_code == 400


@pytest.mark.parametrize(
    "model,default_ttl,extra_body,expected",
    [
        (CHAT_MODEL, "5m", None, None),
        (CHAT_MODEL, "1h", None, "1h"),
        (CHAT_MODEL, "1h", {"prompt_caching": {"ttl": "5m"}}, None),
        (CHAT_MODEL, "5m", {"prompt_caching": {"ttl": "1h"}}, "1h"),
        (CHAT_MODEL, "1h", {"prompt_caching": {"ttl": "1d"}}, "1h"),  # an unknown TTL keeps the setting
        # Claude 3.7 Sonnet and Nova cache, but only with the default TTL.
        ("us.anthropic.claude-3-7-sonnet-20250219-v1:0", "1h", None, None),
        ("amazon.nova-pro-v1:0", "1h", None, None),
    ],
)
def test_cache_point_ttl(client, runtime, monkeypatch, model, default_ttl, extra_body, expected):
    monkeypatch.setattr(bedrock_module, "ENABLE_PROMPT_CACHING", True)
    monkeypatch.setattr(bedrock_module, "PROMPT_CACHE_TTL", default_ttl)
    monkeypatch.setitem(catalog.bedrock_model_list, model, {"modalities": ["TEXT"]})
    runtime.converse.return_value = converse_result([{"text": "ok"}])
    assert chat(client, model=model, messages=SYSTEM_AND_USER, extra_body=extra_body).status_code == 200
    args = sent_args(runtime)
    points = [b["cachePoint"] for b in args["system"] if "cachePoint" in b] + [
        b["cachePoint"] for m in args["messages"] for b in m["content"] if "cachePoint" in b
    ]
    assert len(points) == 2
    assert all(p.get("ttl") == expected for p in points)


def test_client_cache_marks_place_the_cache_points(client, runtime, monkeypatch):
    """A client that marks its stable prefix ends (OpenClaw's cacheControlFormat "anthropic")
    gets points there and nowhere else: not after the dynamic system tail, and not after a
    note re-sent at the end of every request, which would make every call miss."""
    monkeypatch.setattr(bedrock_module, "ENABLE_PROMPT_CACHING", True)
    monkeypatch.setattr(bedrock_module, "PROMPT_CACHE_TTL", "1h")
    monkeypatch.setitem(catalog.bedrock_model_list, CHAT_MODEL, {"modalities": ["TEXT"]})
    runtime.converse.return_value = converse_result([{"text": "ok"}])
    mark = {"type": "ephemeral"}
    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": "stable", "cache_control": mark}, {"type": "text", "text": "dynamic"}],
        },
        {"role": "user", "content": "question"},
        {
            "role": "assistant",
            "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "t1", "content": [{"type": "text", "text": "out", "cache_control": mark}]},
        {"role": "user", "content": "context note"},
    ]
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}, "cache_control": mark}]
    assert chat(client, messages=messages, tools=tools).status_code == 200
    args = sent_args(runtime)
    assert args["system"] == [{"text": "stable"}, {"cachePoint": {"type": "default", "ttl": "1h"}}, {"text": "dynamic"}]
    last = args["messages"][-1]["content"]
    assert [next(iter(b)) for b in last] == ["toolResult", "cachePoint", "text"]
    assert args["toolConfig"]["tools"][-1] == {"cachePoint": {"type": "default", "ttl": "1h"}}
    points = [b for m in args["messages"] for b in m["content"] if "cachePoint" in b]
    assert len(points) == 1


def test_client_cache_marks_follow_the_caching_switch(client, runtime, monkeypatch):
    monkeypatch.setattr(bedrock_module, "ENABLE_PROMPT_CACHING", False)
    monkeypatch.setitem(catalog.bedrock_model_list, CHAT_MODEL, {"modalities": ["TEXT"]})
    runtime.converse.return_value = converse_result([{"text": "ok"}])
    mark = {"type": "ephemeral"}
    messages = [
        {"role": "system", "content": [{"type": "text", "text": "s", "cache_control": mark}]},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "a", "cache_control": mark},
                {"type": "text", "text": " ", "cache_control": mark},
            ],
        },
    ]
    assert chat(client, messages=messages).status_code == 200
    assert cache_points(sent_args(runtime)) == (0, 0)
    monkeypatch.setattr(bedrock_module, "ENABLE_PROMPT_CACHING", True)
    assert chat(client, messages=messages).status_code == 200
    assert cache_points(sent_args(runtime)) == (1, 1)  # a blank marked part adds no second point


def test_client_cache_marks_ignored_for_models_without_caching(client, runtime, monkeypatch):
    model = "apac.anthropic.claude-3-haiku-20240307-v1:0"
    monkeypatch.setitem(catalog.bedrock_model_list, model, {"modalities": ["TEXT"]})
    runtime.converse.return_value = converse_result([{"text": "ok"}])
    messages = [
        {"role": "system", "content": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}]},
        {"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}]},
    ]
    assert chat(client, model=model, messages=messages).status_code == 200
    assert cache_points(sent_args(runtime)) == (0, 0)


# --- responses: usage, finish reasons, errors ---------------------------------------


def test_usage_counts_cached_tokens(client, runtime):
    result = converse_result([{"text": "ok"}])
    result["usage"] = {"inputTokens": 3, "outputTokens": 2, "totalTokens": 25, "cacheReadInputTokens": 20}
    runtime.converse.return_value = result
    usage = chat(client).json()["usage"]
    assert (usage["prompt_tokens"], usage["completion_tokens"], usage["prompt_tokens_details"]["cached_tokens"]) == (
        23,
        2,
        20,
    )


def test_usage_reports_cache_writes(client, runtime):
    result = converse_result([{"text": "ok"}])
    result["usage"] = {
        "inputTokens": 3,
        "outputTokens": 2,
        "totalTokens": 45,
        "cacheReadInputTokens": 20,
        "cacheWriteInputTokens": 20,
    }
    runtime.converse.return_value = result
    details = chat(client).json()["usage"]["prompt_tokens_details"]
    assert (details["cached_tokens"], details["cache_write_tokens"]) == (20, 20)


@pytest.mark.parametrize("stream_options,expect_usage", [({"include_usage": True}, True), ({}, False), (None, False)])
def test_stream_usage_chunk_only_when_requested(client, runtime, stream_options, expect_usage):
    events = [
        {"messageStart": {"role": "assistant"}},
        {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "ok"}}},
        {"messageStop": {"stopReason": "end_turn"}},
        {"metadata": {"usage": {"inputTokens": 3, "outputTokens": 1, "totalTokens": 4}}},
    ]
    runtime.converse_stream.return_value = {"stream": iter(events)}
    body = {"stream": True} if stream_options is None else {"stream": True, "stream_options": stream_options}
    lines = [line for line in chat(client, **body).text.splitlines() if line.startswith("data: {")]
    usage_chunks = [json.loads(line[6:]) for line in lines if json.loads(line[6:])["choices"] == []]
    assert bool(usage_chunks) is expect_usage
    content_chunks = [json.loads(line[6:]) for line in lines if json.loads(line[6:])["choices"]]
    assert all("usage" in chunk and chunk["usage"] is None for chunk in content_chunks)


def test_stream_usage_chunk_reports_cache_writes_alone(client, runtime):
    usage = {"inputTokens": 3, "outputTokens": 1, "totalTokens": 34, "cacheWriteInputTokens": 30}
    events = [
        {"messageStart": {"role": "assistant"}},
        {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "ok"}}},
        {"messageStop": {"stopReason": "end_turn"}},
        {"metadata": {"usage": usage}},
    ]
    runtime.converse_stream.return_value = {"stream": iter(events)}
    response = chat(client, stream=True, stream_options={"include_usage": True})
    lines = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")]
    final = next(chunk for chunk in lines if chunk["choices"] == [])["usage"]
    assert final["prompt_tokens"] == 33
    assert final["prompt_tokens_details"] == {"cached_tokens": 0, "cache_write_tokens": 30, "audio_tokens": 0}


@pytest.mark.parametrize(
    "stop_reason,expected",
    [
        ("end_turn", "stop"),
        ("max_tokens", "length"),
        ("tool_use", "tool_calls"),
        ("guardrail_intervened", "content_filter"),
        ("model_context_window_exceeded", "length"),
        ("malformed_tool_use", "stop"),
        ("something_new", "stop"),
    ],
)
def test_finish_reasons_stay_within_the_openai_set(client, runtime, stop_reason, expected):
    runtime.converse.return_value = converse_result([{"text": "ok"}], stop_reason=stop_reason)
    assert chat(client).json()["choices"][0]["finish_reason"] == expected


@pytest.mark.parametrize(
    "code,status,exposed",
    [
        ("ValidationException", 400, True),
        ("ResourceNotFoundException", 404, True),
        ("ThrottlingException", 429, True),
        ("ServiceQuotaExceededException", 429, True),
        ("AccessDeniedException", 403, False),
        ("ModelNotReadyException", 503, False),
        ("ServiceUnavailableException", 503, False),
        ("ModelTimeoutException", 504, False),
        ("ModelErrorException", 502, False),
        ("InternalServerException", 500, False),
    ],
)
def test_bedrock_error_codes_map_to_statuses(client, runtime, code, status, exposed):
    runtime.converse.side_effect = client_error(code, "detail-from-bedrock")
    response = chat(client)
    assert response.status_code == status
    assert ("detail-from-bedrock" in response.text) is exposed


@pytest.mark.parametrize(
    "error,status",
    [
        (lambda: ReadTimeoutError(endpoint_url="https://bedrock-runtime"), 504),
        (lambda: EndpointConnectionError(endpoint_url="https://bedrock-runtime"), 503),
        (lambda: ConnectionClosedError(endpoint_url="https://bedrock-runtime"), 503),
    ],
)
def test_connection_failures_are_gateway_errors_not_500(client, runtime, error, status):
    runtime.converse.side_effect = error()
    assert chat(client).status_code == status


def test_a_read_timeout_inside_a_stream_is_a_504_error_event(client, runtime):
    import urllib3.exceptions

    def events():
        yield {"messageStart": {"role": "assistant"}}
        # botocore's event stream passes urllib3's exception through unwrapped.
        raise urllib3.exceptions.ReadTimeoutError(None, "/", "read timed out")

    runtime.converse_stream.return_value = {"stream": events()}
    body = chat(client, stream=True).text
    assert '"type":"api_error"' in body.replace(" ", "") and "did not answer in time" in body


def test_a_reset_connection_inside_a_stream_is_a_503_error_event(client, runtime):
    import urllib3.exceptions

    def events():
        yield {"messageStart": {"role": "assistant"}}
        raise urllib3.exceptions.ProtocolError("Connection reset by peer")

    runtime.converse_stream.return_value = {"stream": events()}
    assert "unreachable" in chat(client, stream=True).text


def test_tool_choice_none_with_tool_history_warns(client, runtime, caplog):
    runtime.converse.return_value = converse_result([{"text": "ok"}])
    messages = [
        {"role": "user", "content": "time?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "get_time", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "t1", "content": "noon"},
    ]
    tools = [{"type": "function", "function": {"name": "get_time"}}]
    assert chat(client, messages=messages, tools=tools, tool_choice="none").status_code == 200
    assert "tool_choice none" in caplog.text


def test_prompt_tokens_are_summed_from_their_parts_not_the_total(client, runtime):
    result = converse_result([{"text": "ok"}])
    # A total that disagrees with its parts must not change the reported prompt tokens.
    result["usage"] = {"inputTokens": 3, "outputTokens": 2, "totalTokens": 999, "cacheReadInputTokens": 10}
    runtime.converse.return_value = result
    usage = chat(client).json()["usage"]
    assert (usage["prompt_tokens"], usage["total_tokens"]) == (13, 15)


def test_unexpected_errors_are_a_generic_500(client, runtime):
    runtime.converse.side_effect = RuntimeError("internal detail")
    response = chat(client)
    assert response.status_code == 500
    assert "internal detail" not in response.text


# --- embeddings: encoding and Nova -------------------------------------------------


def test_base64_embeddings_decode_to_float32(client, runtime):
    import base64
    import struct

    runtime.invoke_model.side_effect = titan_response
    item = embed(client, model=TITAN_V2, input="a", encoding_format="base64").json()["data"][0]
    assert struct.unpack("<2f", base64.b64decode(item["embedding"])) == pytest.approx((0.1, 0.2))


def test_nova_embeddings_use_the_requested_dimension(client, runtime):
    def nova_response(body, **_kwargs):
        dimension = json.loads(body)["singleEmbeddingParams"]["embeddingDimension"]
        return invoke_result({"embeddings": [{"embeddingType": "TEXT", "embedding": [0.0] * dimension}]})

    runtime.invoke_model.side_effect = nova_response
    model = "amazon.nova-2-multimodal-embeddings-v1:0"
    assert len(embed(client, model=model, input="a", dimensions=256).json()["data"][0]["embedding"]) == 256
    assert embed(client, model=model, input="a", dimensions=300).status_code == 400


def test_unknown_embedding_model_is_rejected(client, runtime):
    assert embed(client, model="no-such-embedder", input="a").status_code == 400


# --- OpenAI SDK contract -------------------------------------------------------------


def test_responses_parse_as_openai_sdk_models(client, runtime):
    from openai.types import CreateEmbeddingResponse
    from openai.types.chat import ChatCompletion, ChatCompletionChunk

    runtime.converse.return_value = converse_result(
        [{"text": "ok"}, {"toolUse": {"toolUseId": "t1", "name": "get_time", "input": {}}}], stop_reason="tool_use"
    )
    ChatCompletion.model_validate(chat(client, tools=[TOOL]).json())

    for chunk in stream_chunks(
        client,
        runtime,
        [
            {"messageStart": {"role": "assistant"}},
            {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "ok"}}},
            {"messageStop": {"stopReason": "end_turn"}},
        ],
    ):
        ChatCompletionChunk.model_validate(chunk)

    runtime.invoke_model.side_effect = titan_response
    CreateEmbeddingResponse.model_validate(embed(client, model=TITAN_V2, input=["a", "b"]).json())


# --- auth --------------------------------------------------------------------------


def test_api_key_is_read_from_secrets_manager(monkeypatch):
    import importlib

    import boto3

    from api import auth

    secrets = boto3.client("secretsmanager")
    secrets.get_secret_value.return_value = {"SecretString": json.dumps({"api_key": "from-secret"})}
    monkeypatch.setattr(boto3, "client", lambda *_args, **_kwargs: secrets)
    monkeypatch.setattr(setting, "API_KEY_SECRET_ARN", "arn:aws:secretsmanager:us-west-2:123456789012:secret:key")
    try:
        assert importlib.reload(auth).api_key == "from-secret"

        secrets.get_secret_value.return_value = {"SecretString": "not json"}
        with pytest.raises(RuntimeError, match="api_key"):
            importlib.reload(auth)
    finally:
        monkeypatch.undo()
        importlib.reload(auth)


# --- response_format -----------------------------------------------------------------

CITY_SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
    "additionalProperties": False,
}
JSON_SCHEMA_FORMAT = {"type": "json_schema", "json_schema": {"name": "city", "schema": CITY_SCHEMA, "strict": True}}


def test_json_schema_response_format_becomes_output_config(client, runtime):
    runtime.converse.return_value = converse_result([{"text": '{"city": "Seoul"}'}])
    assert chat(client, response_format=JSON_SCHEMA_FORMAT).status_code == 200
    json_schema = sent_args(runtime)["outputConfig"]["textFormat"]["structure"]["jsonSchema"]
    assert json_schema["name"] == "city"
    assert json.loads(json_schema["schema"]) == CITY_SCHEMA


@pytest.mark.parametrize("response_format", [{"type": "json_schema"}, {"type": "yaml"}])
def test_invalid_response_format_is_a_client_error(client, runtime, response_format):
    assert chat(client, response_format=response_format).status_code == 400


def test_json_object_response_format_adds_an_instruction(client, runtime):
    runtime.converse.return_value = converse_result([{"text": "{}"}])
    chat(client, response_format={"type": "json_object"})
    args = sent_args(runtime)
    assert "outputConfig" not in args
    assert args["system"] == [{"text": bedrock_module.JSON_OBJECT_INSTRUCTION}]


def test_text_response_format_changes_nothing(client, runtime):
    runtime.converse.return_value = converse_result([{"text": "ok"}])
    chat(client, response_format={"type": "text"})
    args = sent_args(runtime)
    assert "outputConfig" not in args and args["system"] == []


def test_json_response_keeps_reasoning_out_of_the_content(client, runtime):
    runtime.converse.return_value = converse_result(
        [{"reasoningContent": {"reasoningText": {"text": "plan"}}}, {"text": '{"city": "Seoul"}'}]
    )
    body = chat(client, response_format=JSON_SCHEMA_FORMAT).json()
    assert json.loads(body["choices"][0]["message"]["content"]) == {"city": "Seoul"}
    assert body["usage"]["completion_tokens_details"]["reasoning_tokens"] > 0


def test_json_stream_keeps_reasoning_out_of_the_content(client, runtime):
    def delta(value):
        return {"contentBlockDelta": {"contentBlockIndex": 0, "delta": value}}

    runtime.converse_stream.return_value = {
        "stream": iter(
            [
                {"messageStart": {"role": "assistant"}},
                delta({"reasoningContent": {"text": "plan"}}),
                delta({"reasoningContent": {"signature": "sig"}}),
                delta({"text": '{"city": "Seoul"}'}),
                {"messageStop": {"stopReason": "end_turn"}},
            ]
        )
    }
    lines = [line for line in chat(client, stream=True, response_format=JSON_SCHEMA_FORMAT).text.splitlines()]
    chunks = [json.loads(line[6:]) for line in lines if line.startswith("data: {")]
    content = "".join(chunk["choices"][0]["delta"].get("content") or "" for chunk in chunks if chunk["choices"])
    assert json.loads(content) == {"city": "Seoul"}


# --- token metrics (CloudWatch embedded metric format) ------------------------------

METRIC_NAMES = ["InputTokens", "OutputTokens", "CacheReadTokens", "CacheWriteTokens"]
SECRET_PROMPT = "my secret prompt 4242"


@pytest.fixture
def token_metrics(monkeypatch):
    monkeypatch.setattr(metrics, "ENABLE_TOKEN_METRICS", True)


def emf_lines(capsys) -> list[dict]:
    out = capsys.readouterr().out
    # Each line must be a JSON object on its own, with nothing before or after it.
    return [json.loads(line) for line in out.splitlines() if line.strip()]


def assert_emf_shape(line: dict, model: str, values: list[int]):
    directive = line["_aws"]["CloudWatchMetrics"]
    assert directive == [
        {
            "Namespace": "BedrockAccessGateway",
            "Dimensions": [["Model"], []],
            "Metrics": [{"Name": name, "Unit": "Count"} for name in METRIC_NAMES],
        }
    ]
    assert isinstance(line["_aws"]["Timestamp"], int)
    assert abs(line["_aws"]["Timestamp"] / 1000 - time.time()) < 60
    # Only the metadata, the model dimension and the four counts: nothing about the caller.
    assert set(line) == {"_aws", "Model", *METRIC_NAMES}
    assert line["Model"] == model
    assert [line[name] for name in METRIC_NAMES] == values


CACHED_USAGE = {
    "inputTokens": 3,
    "outputTokens": 2,
    "totalTokens": 45,
    "cacheReadInputTokens": 20,
    "cacheWriteInputTokens": 20,
}


def test_chat_writes_one_emf_line(client, runtime, token_metrics, capsys):
    result = converse_result([{"text": "answer"}])
    result["usage"] = CACHED_USAGE
    runtime.converse.return_value = result
    capsys.readouterr()
    assert chat(client, messages=[{"role": "user", "content": SECRET_PROMPT}]).status_code == 200
    out = capsys.readouterr().out
    assert SECRET_PROMPT not in out and "answer" not in out and "test-api-key" not in out
    lines = [json.loads(line) for line in out.splitlines()]
    assert len(lines) == 1
    assert_emf_shape(lines[0], CHAT_MODEL, [3, 2, 20, 20])


@pytest.mark.parametrize("stream_options", [None, {"include_usage": True}])
def test_stream_writes_one_emf_line(client, runtime, token_metrics, capsys, stream_options):
    events = [
        {"messageStart": {"role": "assistant"}},
        {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "answer"}}},
        {"messageStop": {"stopReason": "end_turn"}},
        {"metadata": {"usage": {"inputTokens": 3, "outputTokens": 1, "totalTokens": 34, "cacheWriteInputTokens": 30}}},
    ]
    runtime.converse_stream.return_value = {"stream": iter(events)}
    capsys.readouterr()
    body = {"stream": True, "messages": [{"role": "user", "content": SECRET_PROMPT}]}
    if stream_options:
        body["stream_options"] = stream_options
    assert chat(client, **body).status_code == 200
    out = capsys.readouterr().out
    assert SECRET_PROMPT not in out and "answer" not in out
    lines = [json.loads(line) for line in out.splitlines()]
    assert len(lines) == 1
    assert_emf_shape(lines[0], CHAT_MODEL, [3, 1, 0, 30])


def test_stream_without_usage_writes_no_line(client, runtime, token_metrics, capsys):
    runtime.converse_stream.return_value = {"stream": iter([{"messageStop": {"stopReason": "end_turn"}}])}
    capsys.readouterr()
    assert chat(client, stream=True).status_code == 200
    assert emf_lines(capsys) == []


def test_embeddings_write_one_emf_line(client, runtime, token_metrics, capsys):
    runtime.invoke_model.side_effect = titan_response
    capsys.readouterr()
    assert embed(client, model=TITAN_V2, input=[SECRET_PROMPT, "b"]).status_code == 200
    out = capsys.readouterr().out
    assert SECRET_PROMPT not in out
    lines = [json.loads(line) for line in out.splitlines()]
    assert len(lines) == 1
    assert_emf_shape(lines[0], TITAN_V2, [4, 0, 0, 0])


def test_token_metrics_are_off_by_default(client, runtime, capsys):
    assert setting.ENABLE_TOKEN_METRICS is False and metrics.ENABLE_TOKEN_METRICS is False
    runtime.converse.return_value = converse_result([{"text": "ok"}])
    runtime.invoke_model.side_effect = titan_response
    capsys.readouterr()
    assert chat(client).status_code == 200
    assert embed(client, model=TITAN_V2, input="a").status_code == 200
    assert capsys.readouterr().out == ""


def test_failed_metrics_write_does_not_fail_the_request(client, runtime, token_metrics, monkeypatch):
    class BrokenStdout:
        def write(self, _text):
            raise OSError("closed")

    monkeypatch.setattr(metrics.sys, "stdout", BrokenStdout())
    runtime.converse.return_value = converse_result([{"text": "ok"}])
    assert chat(client).status_code == 200


@pytest.mark.parametrize("model,expected", [("a" * 1025, "other"), ("bad\nid", "other"), ("", "other")])
def test_invalid_dimension_values_are_replaced(model, expected):
    line = json.loads(metrics.token_metrics_line(model, {"inputTokens": 1}))
    assert line["Model"] == expected
    assert [line[name] for name in METRIC_NAMES] == [1, 0, 0, 0]


@pytest.mark.parametrize("value,expected", [("", "Default"), ("  My/App ", "My/App")])
def test_namespace_setting(monkeypatch, value, expected):
    monkeypatch.setenv("SOME_NAMESPACE", value)
    assert setting._env_namespace("SOME_NAMESPACE", "Default") == expected


@pytest.mark.parametrize("value", ["AWS/Bedrock", "x" * 256, "caf\u00e9"])
def test_invalid_namespace_fails_fast(monkeypatch, value):
    monkeypatch.setenv("SOME_NAMESPACE", value)
    with pytest.raises(RuntimeError):
        setting._env_namespace("SOME_NAMESPACE", "Default")


@pytest.mark.parametrize("value,expected", [("", None), ("app=openclaw", ("app", "openclaw")), (" k = v ", ("k", "v"))])
def test_billing_tag_is_key_value(monkeypatch, value, expected):
    monkeypatch.setenv("SOME_TAG", value)
    assert setting._env_tag("SOME_TAG") == expected


@pytest.mark.parametrize("value", ["", " , "])
def test_required_list_setting_needs_an_item(monkeypatch, value):
    monkeypatch.setenv("SOME_LIST", value)
    assert setting._env_list("SOME_LIST", "a") == []
    with pytest.raises(RuntimeError):
        setting._env_list("SOME_LIST", "a", required=True)


@pytest.mark.parametrize("value", ["app", "=openclaw"])
def test_invalid_billing_tag_fails_fast(monkeypatch, value):
    monkeypatch.setenv("SOME_TAG", value)
    with pytest.raises(RuntimeError):
        setting._env_tag("SOME_TAG")
