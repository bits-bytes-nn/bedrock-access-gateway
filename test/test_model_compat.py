"""Tests for the per-model request and response adjustments in the Converse translation."""

import pytest
from fastapi import HTTPException

from api.models import catalog
from api.models.bedrock import BedrockModel
from api.schema import ChatRequest, Usage

NEW_CLAUDE = [
    "global.anthropic.claude-opus-5-5",
    "global.anthropic.claude-sonnet-5-5",
    "global.anthropic.claude-haiku-5-5",
    "global.anthropic.claude-opus-4-8",
    "us.anthropic.claude-opus-4-7",
    "anthropic.claude-sonnet-5",
]
OLDER_CLAUDE = [
    "global.anthropic.claude-sonnet-4-5-20250929-v1:0",
    "global.anthropic.claude-haiku-4-5-20251001-v1:0",
    "global.anthropic.claude-opus-4-5-20251101-v1:0",
]
PREFILL = [
    {"role": "user", "content": "Count to 5"},
    {"role": "assistant", "content": "1, 2,"},
]


@pytest.fixture
def gateway():
    return BedrockModel()


def build(gateway, **kwargs):
    kwargs.setdefault("messages", [{"role": "user", "content": "hi"}])
    return gateway._parse_request(ChatRequest(**kwargs))


@pytest.mark.parametrize("model_id", NEW_CLAUDE)
def test_sampling_params_dropped_for_models_that_reject_them(gateway, model_id):
    args = build(gateway, model=model_id, max_tokens=100, temperature=0.5, top_p=0.9)
    assert args["inferenceConfig"] == {"maxTokens": 100}


@pytest.mark.parametrize("model_id", OLDER_CLAUDE)
def test_temperature_kept_for_older_models(gateway, model_id):
    args = build(gateway, model=model_id, max_tokens=100, temperature=0.5, top_p=0.9)
    assert args["inferenceConfig"] == {"maxTokens": 100, "temperature": 0.5}


def test_sampling_params_dropped_for_application_profile(gateway, monkeypatch):
    arn = "arn:aws:bedrock:ap-northeast-2:123456789012:application-inference-profile/abc"
    monkeypatch.setitem(catalog.profile_models, arn, "anthropic.claude-opus-5-5")
    args = build(gateway, model=arn, max_tokens=100, temperature=0.5)
    assert "temperature" not in args["inferenceConfig"]


@pytest.mark.parametrize("model_id", NEW_CLAUDE)
def test_reasoning_effort_maps_to_adaptive_thinking(gateway, model_id):
    args = build(gateway, model=model_id, reasoning_effort="low")
    assert args["additionalModelRequestFields"] == {
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "low"},
    }


def test_reasoning_effort_uses_budget_for_older_claude(gateway):
    args = build(gateway, model=OLDER_CLAUDE[0], max_tokens=4000, reasoning_effort="medium")
    assert args["additionalModelRequestFields"] == {"reasoning_config": {"type": "enabled", "budget_tokens": 2400}}


def test_reasoning_budget_raised_to_bedrock_minimum(gateway):
    args = build(gateway, model=OLDER_CLAUDE[0], max_tokens=2048, reasoning_effort="low")
    assert args["additionalModelRequestFields"]["reasoning_config"]["budget_tokens"] == 1024


def test_reasoning_rejected_when_max_tokens_cannot_fit_budget(gateway):
    with pytest.raises(HTTPException) as exc:
        build(gateway, model=OLDER_CLAUDE[0], max_tokens=1000, reasoning_effort="low")
    assert exc.value.status_code == 400


@pytest.mark.parametrize("model_id", NEW_CLAUDE + ["global.anthropic.claude-sonnet-4-6"])
def test_continuation_prompt_added_when_prefill_unsupported(gateway, model_id):
    messages = build(gateway, model=model_id, max_tokens=50, messages=PREFILL)["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]


@pytest.mark.parametrize("model_id", OLDER_CLAUDE)
def test_prefill_kept_for_models_that_support_it(gateway, model_id):
    messages = build(gateway, model=model_id, max_tokens=50, messages=PREFILL)["messages"]
    assert messages[-1]["role"] == "assistant"


def test_redacted_reasoning_does_not_break_response(gateway):
    content = [{"reasoningContent": {"redactedContent": b"\x00\x01"}}, {"text": "ok"}]
    response = gateway._create_response(
        model="global.openai.gpt-6.1-sol",
        message_id="id",
        content=content,
        finish_reason="end_turn",
        usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )
    assert response.choices[0].message.content == "ok"
    assert response.usage.completion_tokens_details is None


def test_reasoning_text_still_wrapped_in_think_tags(gateway):
    content = [{"reasoningContent": {"reasoningText": {"text": "plan"}}}, {"text": "ok"}]
    response = gateway._create_response(
        model="global.moonshotai.kimi-k3",
        message_id="id",
        content=content,
        finish_reason="end_turn",
        usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )
    assert response.choices[0].message.content == "<think>plan</think>ok"


def test_redacted_reasoning_stream_chunk_is_skipped(gateway):
    chunk = {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"reasoningContent": {"redactedContent": b"x"}}}}
    assert gateway._create_response_stream("global.openai.gpt-6.1-sol", "id", chunk) is None


@pytest.mark.parametrize("model_id", OLDER_CLAUDE + ["anthropic.claude-3-7-sonnet-20250219-v1:0"])
def test_budget_thinking_drops_sampling_and_forced_tool_choice(gateway, model_id):
    # Bedrock: "`temperature` may only be set to 1 when thinking is enabled" and
    # "Thinking may not be enabled when tool_choice forces tool use".
    tools = [{"type": "function", "function": {"name": "get_time"}}]
    args = build(
        gateway,
        model=model_id,
        max_tokens=4000,
        temperature=0.2,
        reasoning_effort="high",
        tools=tools,
        tool_choice="required",
    )
    assert args["inferenceConfig"] == {"maxTokens": 4000}
    assert args["toolConfig"]["toolChoice"] == {"auto": {}}


@pytest.mark.parametrize(
    "model_id,effort,fields",
    [
        # Effort levels beyond low/medium/high are passed on for Bedrock to accept or reject.
        (NEW_CLAUDE[0], "max", {"thinking": {"type": "adaptive"}, "output_config": {"effort": "max"}}),
        ("global.openai.gpt-6.2-sol", "xhigh", {"reasoning_config": "xhigh"}),
    ],
)
def test_reasoning_effort_levels_are_passed_on(gateway, model_id, effort, fields):
    args = build(gateway, model=model_id, max_tokens=2000, reasoning_effort=effort)
    assert args["additionalModelRequestFields"] == fields


def test_adaptive_thinking_also_turns_a_forced_tool_choice_into_auto(gateway):
    # Haiku 5.5 accepts a forced tool choice, but not while thinking.
    tools = [{"type": "function", "function": {"name": "get_time"}}]
    model = "global.anthropic.claude-haiku-5-5"
    assert build(gateway, model=model, tools=tools, tool_choice="required")["toolConfig"]["toolChoice"] == {"any": {}}
    args = build(gateway, model=model, tools=tools, tool_choice="required", reasoning_effort="low")
    assert args["toolConfig"]["toolChoice"] == {"auto": {}}


def test_budgeted_thinking_takes_only_low_medium_or_high(gateway):
    with pytest.raises(HTTPException) as error:
        build(gateway, model=OLDER_CLAUDE[1], max_tokens=4000, reasoning_effort="max")
    assert error.value.status_code == 400


def test_thinking_through_extra_body_also_drops_temperature(gateway):
    thinking = {"thinking": {"type": "enabled", "budget_tokens": 1024}}
    args = build(gateway, model=OLDER_CLAUDE[0], max_tokens=2000, temperature=0.2, extra_body=thinking)
    assert args["inferenceConfig"] == {"maxTokens": 2000}
    assert args["additionalModelRequestFields"] == thinking


def test_reasoning_effort_is_ignored_by_claude_without_thinking(gateway):
    args = build(gateway, model="anthropic.claude-3-5-sonnet-20240620-v1:0", max_tokens=100, reasoning_effort="low")
    assert "additionalModelRequestFields" not in args


def test_returned_reasoning_is_not_sent_back_as_text(gateway):
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "<think>plan\nmore</think>Hello"},
        {"role": "user", "content": "again"},
    ]
    sent = build(gateway, model=NEW_CLAUDE[0], max_tokens=50, messages=messages)["messages"]
    assert sent[1]["content"] == [{"text": "Hello"}]


def test_every_returned_reasoning_block_is_removed_from_history(gateway):
    # A stream with reasoning, text, more reasoning and a tool call returns two blocks.
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "<think>r1</think>Hello<think>r2</think>"},
        {"role": "user", "content": "again"},
    ]
    sent = build(gateway, model=NEW_CLAUDE[0], max_tokens=50, messages=messages)["messages"]
    assert sent[1]["content"] == [{"text": "Hello"}]


@pytest.mark.parametrize(
    "content,expected",
    [
        ("  <think>a</think><think>b</think>ok", "ok"),
        ("<think>a</think>ok<think>b</think>\n<think>c</think>", "ok"),
        ("<think>unclosed reasoning", "<think>unclosed reasoning"),
    ],
)
def test_gateway_reasoning_blocks_are_removed(gateway, content, expected):
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": content},
        {"role": "user", "content": "x"},
    ]
    sent = build(gateway, model=NEW_CLAUDE[0], max_tokens=50, messages=messages)["messages"]
    assert sent[1]["content"] == [{"text": expected}]


@pytest.mark.parametrize(
    "text,expected",
    [
        # Each loop runs over every block, so a quadratic scan would take far longer than the limit.
        ("<think>a</think>" * 60_000 + "ok", "ok"),
        ("ok" + " <think>a</think>" * 60_000, "ok"),
        ("x" + "<think>a</think>" * 60_000 + "x", None),
        ("<think>" * 100_000, None),
        (" " * 1_000_000 + "x", None),
    ],
)
def test_reasoning_is_stripped_in_linear_time(text, expected):
    # A regex whose block body could cross a closing tag took seconds for 25 blocks.
    import time

    from api.models.bedrock import _strip_reasoning

    started = time.monotonic()
    result = _strip_reasoning(text)
    assert time.monotonic() - started < 0.5
    assert result == (text if expected is None else expected)


def test_think_tags_inside_an_answer_are_kept(gateway):
    text = "R1 writes <think>...</think> before its answer."
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": text},
        {"role": "user", "content": "again"},
    ]
    sent = build(gateway, model=NEW_CLAUDE[0], max_tokens=50, messages=messages)["messages"]
    assert sent[1]["content"] == [{"text": text}]


@pytest.mark.parametrize("model_id", [NEW_CLAUDE[0], OLDER_CLAUDE[0]])
def test_reasoning_effort_none_turns_claude_thinking_off(gateway, model_id):
    args = build(gateway, model=model_id, max_tokens=100, reasoning_effort="none")
    assert "additionalModelRequestFields" not in args


def test_reasoning_effort_none_is_passed_on_to_models_that_take_a_level(gateway):
    # Bedrock, 2026-12: GPT-6.2 rejects "none" and "minimal" ("The provided request is not valid").
    # Passing it on returns that 400; dropping it would reason at the default level instead.
    args = build(gateway, model="global.openai.gpt-6.2-sol", max_tokens=100, reasoning_effort="none")
    assert args["additionalModelRequestFields"] == {"reasoning_config": "none"}


def test_disabled_thinking_keeps_temperature_and_tool_choice(gateway):
    tools = [{"type": "function", "function": {"name": "get_time"}}]
    args = build(
        gateway,
        model=OLDER_CLAUDE[0],
        max_tokens=100,
        temperature=0.2,
        tools=tools,
        tool_choice="required",
        extra_body={"thinking": {"type": "disabled"}},
    )
    assert args["inferenceConfig"]["temperature"] == 0.2
    assert args["toolConfig"]["toolChoice"] == {"any": {}}
