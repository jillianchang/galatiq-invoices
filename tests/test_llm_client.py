"""LLM client behavior with a fake OpenAI client: no key, no network."""

from types import SimpleNamespace

import openai
import pytest
from pydantic import BaseModel

from src.config import Settings, load_policy
from src.llm.cache import LLMCache
from src.llm.client import (
    CacheMiss,
    LLMClient,
    LLMUnavailable,
    PromptTooLarge,
    StructuredOutputError,
    ToolCallRejected,
    parse_wait_seconds,
    strict_json_schema,
)
from src.llm.pacer import TokenPacer
from tests.fakes import FakeClock, FakeOpenAI, completion, http_error, make_client


class Item(BaseModel):
    name: str
    qty: int | None = None


class Nested(BaseModel):
    items: list[Item]
    default: str | None = None  # a property literally named "default" must survive


MSGS = [{"role": "user", "content": "extract"}]


def test_roles_route_to_model_tiers(tmp_path):
    fake = FakeOpenAI(completion("hi"), completion("hi"))
    client, _, _ = make_client(tmp_path, fake)
    client.complete("extraction", MSGS)
    client.complete("critic", MSGS)
    assert [r["model"] for r in fake.requests] == ["fast-m", "strong-m"]
    assert fake.requests[0]["reasoning_effort"] == "low"
    assert fake.requests[0]["temperature"] == 0


def test_record_then_replay_costs_no_calls(tmp_path):
    fake = FakeOpenAI(completion('{"name": "WidgetA", "qty": 3}'))
    client, _, _ = make_client(tmp_path, fake)
    first, resp1 = client.structured("extraction", MSGS, Item)
    assert first == Item(name="WidgetA", qty=3) and not resp1.cache_hit
    assert resp1.usage["cached_tokens"] == 5

    second, resp2 = client.structured("extraction", MSGS, Item)  # same request: cache hit
    assert second == first and resp2.cache_hit
    assert len(fake.requests) == 1

    replay, _, _ = make_client(tmp_path, FakeOpenAI(), mode="replay")
    assert replay.structured("extraction", MSGS, Item)[0] == first
    with pytest.raises(CacheMiss):
        replay.complete("extraction", [{"role": "user", "content": "changed prompt"}])


def test_live_mode_always_calls_and_never_writes(tmp_path):
    fake = FakeOpenAI(completion("a"), completion("b"))
    client, _, _ = make_client(tmp_path, fake, mode="live")
    client.complete("approval", MSGS)
    client.complete("approval", MSGS)
    assert len(fake.requests) == 2
    assert not (tmp_path / "cache").exists()


def test_strict_schema_request_and_fallback_to_json_mode(tmp_path):
    rejected = http_error(
        openai.BadRequestError, 400, body="response_format json_schema unsupported"
    )
    fake = FakeOpenAI(rejected, completion('{"name": "X"}'))
    client, _, events = make_client(tmp_path, fake)
    parsed, resp = client.structured("extraction", MSGS, Item)
    assert parsed.name == "X"
    assert fake.requests[0]["response_format"]["type"] == "json_schema"
    assert fake.requests[0]["response_format"]["json_schema"]["strict"] is True
    assert fake.requests[1]["response_format"] == {"type": "json_object"}
    assert "JSON schema" in fake.requests[1]["messages"][-1]["content"]
    assert resp.fallbacks == ["json_object mode instead of strict json_schema"]
    assert events[0][0] == "llm_capability_fallback"


def test_reasoning_effort_dropped_when_rejected(tmp_path):
    rejected = http_error(
        openai.BadRequestError, 400, body="unsupported parameter: reasoning_effort"
    )
    fake = FakeOpenAI(rejected, completion("ok"), completion("ok2"))
    client, _, _ = make_client(tmp_path, fake)
    client.complete("approval", MSGS)
    client.complete("approval", [{"role": "user", "content": "again"}])
    assert "reasoning_effort" in fake.requests[0]
    assert "reasoning_effort" not in fake.requests[1]
    assert "reasoning_effort" not in fake.requests[2]  # remembered per model


def test_unrelated_bad_request_fails_closed(tmp_path):
    fake = FakeOpenAI(http_error(openai.BadRequestError, 400, body="messages must be non-empty"))
    client, _, _ = make_client(tmp_path, fake)
    with pytest.raises(LLMUnavailable):
        client.complete("approval", MSGS)


def test_rate_limit_waits_the_stated_time(tmp_path):
    limited = http_error(openai.RateLimitError, 429, headers={"retry-after": "7"})
    fake = FakeOpenAI(limited, completion("ok"))
    client, clock, events = make_client(tmp_path, fake)
    resp = client.complete("approval", MSGS)
    assert resp.content == "ok"
    assert 7 in clock.sleeps
    assert ("llm_rate_limited", {"model": "strong-m", "wait_s": 7.0}) in events


def test_server_errors_back_off_then_give_up(tmp_path):
    errors = [http_error(openai.InternalServerError, 500) for _ in range(3)]
    client, clock, _ = make_client(tmp_path, FakeOpenAI(*errors), max_retries=2)
    with pytest.raises(LLMUnavailable, match="3 attempts"):
        client.complete("approval", MSGS)
    assert clock.sleeps == [1.0, 2.0, 4.0]


def test_oversized_prompt_is_refused_before_calling(tmp_path):
    fake = FakeOpenAI()
    client, _, _ = make_client(tmp_path, fake, max_prompt_tokens=50)
    with pytest.raises(PromptTooLarge):
        client.complete("critic", [{"role": "user", "content": "x" * 1000}])
    assert fake.requests == []


def test_invalid_structured_output_raises_with_raw_text(tmp_path):
    fake = FakeOpenAI(completion('{"qty": "lots"}'))
    client, _, _ = make_client(tmp_path, fake)
    with pytest.raises(StructuredOutputError) as exc:
        client.structured("extraction", MSGS, Item)
    assert exc.value.raw == '{"qty": "lots"}'


def test_tool_calls_are_returned(tmp_path):
    call = SimpleNamespace(
        id="c1", function=SimpleNamespace(name="check_stock", arguments='{"item": "WidgetA"}')
    )
    fake = FakeOpenAI(completion(None, tool_calls=[call]))
    client, _, _ = make_client(tmp_path, fake)
    resp = client.complete("investigator", MSGS, tools=[{"type": "function"}])
    assert resp.tool_calls == [
        {"id": "c1", "name": "check_stock", "arguments": '{"item": "WidgetA"}'}
    ]


def test_missing_key_fails_closed(tmp_path):
    policy = load_policy().llm
    settings = Settings(None, None, "m", "m", "record", tmp_path)
    client = LLMClient(settings, policy, cache=LLMCache(tmp_path))
    with pytest.raises(LLMUnavailable, match="LLM_API_KEY"):
        client.complete("approval", MSGS)


def test_strict_schema_closes_objects_and_requires_all_fields():
    schema = strict_json_schema(Nested)
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["items", "default"]
    assert "default" in schema["properties"]  # property named "default" kept
    assert "default" not in schema["properties"]["default"]  # default value stripped
    item = schema["$defs"]["Item"]
    assert item["additionalProperties"] is False and item["required"] == ["name", "qty"]


def test_parse_wait_seconds():
    assert parse_wait_seconds({"retry-after": "3"}) == 3.0
    assert parse_wait_seconds({"x-ratelimit-reset-tokens": "7.66s"}) == pytest.approx(7.66)
    assert parse_wait_seconds({"x-ratelimit-reset-tokens": "2m59.5s"}) == pytest.approx(179.5)
    assert parse_wait_seconds({"x-ratelimit-reset-requests": "500ms"}) == pytest.approx(0.5)
    assert parse_wait_seconds({}) is None


def test_pacer_waits_for_window_and_honors_penalty():
    clock = FakeClock()
    pacer = TokenPacer(8000, clock=clock, sleep=clock.sleep)
    pacer.acquire(5000)
    _, waited = pacer.acquire(5000)  # doesn't fit: wait for the first to age out
    assert waited == pytest.approx(60.0)
    pacer.penalize(10)
    _, waited = pacer.acquire(1)
    assert waited >= 10


def test_a_rejected_tool_call_is_recorded_and_replayed(tmp_path):
    """Replay must follow the path the live run took, including a provider rejecting a
    tool call; otherwise the request after the rejection never matches a recording."""
    rejection = http_error(
        openai.BadRequestError,
        400,
        body="Tool call validation failed: attempted to call tool 'json' which was not in "
        "request.tools",
    )
    messages = [{"role": "user", "content": "review this"}]
    tools = [{"type": "function", "function": {"name": "submit_review", "parameters": {}}}]
    recorder, _, _ = make_client(tmp_path, FakeOpenAI(rejection), mode="record")
    with pytest.raises(ToolCallRejected) as live:
        recorder.complete("critic", messages, tools=tools, tool_choice="auto")

    nothing = FakeOpenAI()  # replay must not reach the provider
    replayer, _, _ = make_client(tmp_path, nothing, mode="replay")
    with pytest.raises(ToolCallRejected) as replayed:
        replayer.complete("critic", messages, tools=tools, tool_choice="auto")
    assert str(replayed.value) == str(live.value)  # same text, so the next request matches
    assert nothing.requests == []


def test_unparseable_model_output_counts_as_a_rejected_call(tmp_path):
    """Groq reports malformed gpt-oss output as a 400 "Parsing failed ... failed_generation":
    a problem with what the model generated, so the caller may ask again, and it's
    recorded like any other rejection."""
    error = http_error(
        openai.BadRequestError,
        400,
        body="Parsing failed. The model generated output that could not be parsed. "
        "See 'failed_generation' for more details.",
    )
    tools = [{"type": "function", "function": {"name": "submit_review", "parameters": {}}}]
    client, _, _ = make_client(tmp_path, FakeOpenAI(error), mode="record")
    with pytest.raises(ToolCallRejected):
        client.complete("critic", [{"role": "user", "content": "x"}], tools=tools)
