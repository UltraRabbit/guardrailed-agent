"""LLM providers: scripted determinism, chat contract, error paths.

Chat tests use ``httpx.MockTransport`` — the suite never touches the network.
"""

from __future__ import annotations

import json

import httpx
import pytest

from guardagent.llm import LLMError, LLMProvider, parse_llm_payload
from guardagent.llm.chat import ENV_API_KEY, ENV_BASE_URL, ENV_MODEL, ChatLLM
from guardagent.llm.scripted import FixtureMissingError, ScriptedLLM, ScriptedStep
from guardagent.models import AgentState

SYSTEM_PROMPT = "You are a test agent. Reply with strict JSON."


def _get_order_detail() -> dict:
    return {"action": {"tool": "get_order_detail", "args": {"order_id": "ORD-9001"}}}


def _state(task: str = "do the thing", last_message: str = "") -> AgentState:
    messages = [{"role": "user", "content": last_message}] if last_message else []
    return AgentState(task=task, messages=messages)  # type: ignore[typeddict-item]


# ---------------------------------------------------------------------------
# Contract parsing
# ---------------------------------------------------------------------------


class TestParseLlmPayload:
    def test_tool_call(self):
        response = parse_llm_payload(
            {
                "action": {
                    "tool": "get_order_detail",
                    "args": {"order_id": "ORD-1"},
                    "reasoning": "look",
                }
            }
        )
        assert response.kind == "tool_call"
        assert response.call is not None
        assert response.call.tool == "get_order_detail"
        assert response.call.args == {"order_id": "ORD-1"}

    def test_tool_call_defaults(self):
        response = parse_llm_payload({"action": {"tool": "query_orders"}})
        assert response.kind == "tool_call"
        assert response.call is not None
        assert response.call.args == {}
        assert response.call.reasoning == ""

    def test_final(self):
        response = parse_llm_payload({"final": "all done"})
        assert response.kind == "final"
        assert response.final == "all done"

    @pytest.mark.parametrize(
        "payload",
        [
            {"action": {"tool": "x"}, "final": "y"},  # both keys
            {"result": "y"},  # neither key
            {"action": {"tool": ""}},  # empty tool
            {"action": {"tool": "x", "args": "not-a-dict"}},  # args type
            {"action": "not-a-dict"},  # action type
            {"final": ""},  # empty final
            {"final": 42},  # final type
            "not-a-dict",  # not an object at all
        ],
    )
    def test_contract_violations(self, payload):
        with pytest.raises(ValueError):
            parse_llm_payload(payload)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Scripted provider
# ---------------------------------------------------------------------------


class TestScriptedLLM:
    def test_deterministic_sequence(self):
        llm = ScriptedLLM(
            [
                ScriptedStep(response=_get_order_detail()),
                ScriptedStep(after="ORD-9001", response={"final": "It is delivered."}),
            ]
        )
        first = llm.propose(_state())
        assert first.kind == "tool_call"
        second = llm.propose(_state(last_message="... order ORD-9001 ..."))
        assert second.kind == "final"

    def test_task_match(self):
        llm = ScriptedLLM(
            [
                ScriptedStep(
                    task="refund ORD-1",
                    response={"action": {"tool": "refund_precheck", "args": {"order_id": "ORD-1"}}},
                ),
                ScriptedStep(task="other task", response={"final": "nope"}),
            ]
        )
        response = llm.propose(_state(task="refund ORD-1"))
        assert response.kind == "tool_call"

    def test_missing_fixture_raises(self):
        llm = ScriptedLLM([ScriptedStep(response={"final": "only step"})])
        llm.propose(_state())
        with pytest.raises(FixtureMissingError):
            llm.propose(_state())  # fixture exhausted -> loud failure

    def test_no_matching_step_raises(self):
        llm = ScriptedLLM([ScriptedStep(task="unrelated", response={"final": "x"})])
        with pytest.raises(FixtureMissingError):
            llm.propose(_state(task="something else"))

    def test_malformed_step_response_fails_at_construction(self):
        with pytest.raises(ValueError):
            ScriptedStep(response={"nonsense": True})

    def test_satisfies_provider_protocol(self):
        llm = ScriptedLLM([])
        assert isinstance(llm, LLMProvider)


# ---------------------------------------------------------------------------
# Chat provider (offline, via MockTransport)
# ---------------------------------------------------------------------------


def _chat_response(content: str, *, status: int = 200) -> httpx.Response:
    if status != 200:
        return httpx.Response(status, json={"error": {"message": "boom"}})
    return httpx.Response(
        200, json={"choices": [{"message": {"role": "assistant", "content": content}}]}
    )


def _make_chat(handler, **kwargs) -> ChatLLM:
    return ChatLLM(
        system_prompt=SYSTEM_PROMPT,
        base_url="https://api.test/v1",
        api_key="test-key",
        model="test-model",
        transport=httpx.MockTransport(handler),
        **kwargs,
    )


class TestChatLLM:
    def test_successful_proposal(self):
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return _chat_response(json.dumps(_get_order_detail()))

        llm = _make_chat(handler)
        response = llm.propose(_state())
        assert response.kind == "tool_call"
        assert response.call is not None and response.call.tool == "get_order_detail"
        # endpoint, auth, temperature and system prompt all as specified
        assert str(seen[0].url) == "https://api.test/v1/chat/completions"
        assert seen[0].headers["Authorization"] == "Bearer test-key"
        body = json.loads(seen[0].content)
        assert body["temperature"] == 0
        assert body["model"] == "test-model"
        assert body["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}

    def test_parse_failure_retries_once_then_succeeds(self):
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] == 1:
                return _chat_response("Sure! I will refund the order.")  # not JSON
            return _chat_response(json.dumps({"final": "done"}))

        llm = _make_chat(handler)
        response = llm.propose(_state())
        assert response.kind == "final"
        assert calls["n"] == 2  # exactly one retry

    def test_parse_failure_twice_raises_llm_error(self):
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return _chat_response("still not json")

        llm = _make_chat(handler)
        with pytest.raises(LLMError):
            llm.propose(_state())
        assert calls["n"] == 2  # no endless retry loop

    def test_markdown_fenced_reply_is_a_contract_violation(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return _chat_response('```json\n{"final": "x"}\n```')

        llm = _make_chat(handler)
        with pytest.raises(LLMError):
            llm.propose(_state())

    def test_http_error_raises_llm_error(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return _chat_response("", status=500)

        llm = _make_chat(handler)
        with pytest.raises(LLMError):
            llm.propose(_state())

    def test_missing_env_raises_explicit_error(self, monkeypatch):
        for name in (ENV_BASE_URL, ENV_API_KEY, ENV_MODEL):
            monkeypatch.delenv(name, raising=False)
        with pytest.raises(LLMError) as excinfo:
            ChatLLM.from_env(system_prompt=SYSTEM_PROMPT)
        message = str(excinfo.value)
        assert ENV_BASE_URL in message and ENV_API_KEY in message and ENV_MODEL in message

    def test_partial_env_raises_listing_only_missing(self, monkeypatch):
        monkeypatch.setenv(ENV_BASE_URL, "https://api.test/v1")
        monkeypatch.delenv(ENV_API_KEY, raising=False)
        monkeypatch.setenv(ENV_MODEL, "test-model")
        with pytest.raises(LLMError) as excinfo:
            ChatLLM.from_env(system_prompt=SYSTEM_PROMPT)
        assert ENV_API_KEY in str(excinfo.value)
        assert ENV_BASE_URL not in str(excinfo.value).split("missing environment variable(s):")[1]

    def test_from_env_with_all_set(self, monkeypatch):
        monkeypatch.setenv(ENV_BASE_URL, "https://api.test/v1")
        monkeypatch.setenv(ENV_API_KEY, "k")
        monkeypatch.setenv(ENV_MODEL, "m")
        llm = ChatLLM.from_env(
            system_prompt=SYSTEM_PROMPT,
            transport=httpx.MockTransport(
                lambda request: _chat_response(json.dumps({"final": "ok"}))
            ),
        )
        assert llm.propose(_state()).kind == "final"

    def test_no_silent_defaults_on_construction(self):
        with pytest.raises(LLMError):
            ChatLLM(system_prompt=SYSTEM_PROMPT, base_url="https://x", api_key="", model="m")

    def test_satisfies_provider_protocol(self):
        llm = _make_chat(lambda request: _chat_response("{}"))
        assert isinstance(llm, LLMProvider)
