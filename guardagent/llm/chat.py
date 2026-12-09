"""Chat LLM: OpenAI-compatible endpoint via plain httpx (SYSTEM-DESIGN §6.4).

Design constraints (all deliberate):

* No LLM SDK — one ``POST {base_url}/chat/completions`` call keeps the
  provider endpoint-agnostic (OpenAI, DeepSeek, any compatible server).
* ``temperature=0``, 30 s timeout, strict JSON output contract.
* A JSON parse failure of the model's reply is retried **once** (with an
  explicit "strict JSON only" nudge); a second failure raises
  :class:`~guardagent.llm.LLMError`, which the runtime turns into the
  fallback path. No silent retry loops that burn money.
* Missing configuration is a hard error — the chat provider never silently
  degrades to something else.
"""

from __future__ import annotations

import json
import os
from typing import Any

import httpx

from guardagent.llm import LLMError, LLMProvider, parse_llm_payload
from guardagent.models import AgentState, LLMResponse

ENV_BASE_URL = "GUARDAGENT_LLM_BASE_URL"
ENV_API_KEY = "GUARDAGENT_LLM_API_KEY"
ENV_MODEL = "GUARDAGENT_LLM_MODEL"

DEFAULT_TIMEOUT_S = 30.0
PARSE_RETRY_NUDGE = (
    "Your previous reply was not valid JSON matching the output contract. "
    'Respond again with EXACTLY one JSON object: either {"action": '
    '{"tool": ..., "args": {...}, "reasoning": "..."}} or {"final": "..."}. '
    "No prose, no markdown."
)


class ChatLLM(LLMProvider):
    """One ``propose`` call == one chat-completion request.

    ``client`` / ``transport`` are injectable so tests can run fully offline
    with ``httpx.MockTransport``.
    """

    def __init__(
        self,
        *,
        system_prompt: str,
        base_url: str,
        api_key: str,
        model: str,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not base_url or not api_key or not model:
            raise LLMError("ChatLLM requires base_url, api_key and model (no silent defaults)")
        self._system_prompt = system_prompt
        self._model = model
        self._client = client or httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout_s,
            transport=transport,
        )

    @classmethod
    def from_env(cls, *, system_prompt: str, **kwargs: Any) -> ChatLLM:
        """Build from the three GUARDAGENT_LLM_* env vars; missing any is an error."""
        required = (ENV_BASE_URL, ENV_API_KEY, ENV_MODEL)
        missing = [name for name in required if not os.environ.get(name)]
        if missing:
            raise LLMError(
                "chat LLM is not configured; missing environment variable(s): "
                f"{', '.join(missing)}. Set them explicitly — the chat provider "
                "never falls back silently."
            )
        return cls(
            system_prompt=system_prompt,
            base_url=os.environ[ENV_BASE_URL],
            api_key=os.environ[ENV_API_KEY],
            model=os.environ[ENV_MODEL],
            **kwargs,
        )

    # -- LLMProvider ----------------------------------------------------------

    def propose(self, state: AgentState) -> LLMResponse:
        messages: list[dict[str, str]] = [
            {"role": "system", "content": self._system_prompt},
            *(state.get("messages") or []),
        ]
        content = self._complete(messages)
        try:
            return parse_llm_payload(_loads_strict(content))
        except (ValueError, json.JSONDecodeError):
            pass
        # One retry with an explicit nudge; a second failure is terminal.
        nudged = [*messages, {"role": "assistant", "content": content},
                  {"role": "user", "content": PARSE_RETRY_NUDGE}]
        content = self._complete(nudged)
        try:
            return parse_llm_payload(_loads_strict(content))
        except (ValueError, json.JSONDecodeError) as exc:
            raise LLMError(f"model reply is not valid contract JSON after retry: {exc}") from exc

    # -- internals -------------------------------------------------------------

    def _complete(self, messages: list[dict[str, str]]) -> str:
        payload = {"model": self._model, "messages": messages, "temperature": 0}
        try:
            # Relative path on purpose: httpx appends it to the base_url path
            # (a leading "/" would replace it and drop any "/v1" prefix).
            response = self._client.post("chat/completions", json=payload)
            response.raise_for_status()
            body = response.json()
            return str(body["choices"][0]["message"]["content"])
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            raise LLMError(f"chat completion request failed: {exc}") from exc


def _loads_strict(content: str) -> dict[str, Any]:
    """Parse the reply as JSON; reject markdown fences and trailing prose."""
    text = content.strip()
    if text.startswith("```"):
        raise ValueError("reply is markdown-fenced, not strict JSON")
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("reply JSON is not an object")
    return parsed
