"""Shared wiring: build a fully-configured runtime + approval store from disk.

The CLI, the Web approval console and the (M4) evaluation script all need the
same thing: a :class:`~guardagent.runtime.AgentRuntime` backed by the
persistent ``state.db`` (checkpointer + approval store) and the mock business
database, so a pending ticket survives a process restart (§7.4) and every
entry point resolves through the *same* :meth:`AgentRuntime.decide`.

This module is that single place. It is deliberately thin — it only assembles
the pieces M1/M2 already define; no guardrail logic lives here.
"""

from __future__ import annotations

import contextlib
import sqlite3
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

from guardagent.approvals import DEFAULT_STATE_DB, SqliteApprovalStore
from guardagent.config import PolicyConfig, load_policy
from guardagent.llm import LLMError, LLMProvider
from guardagent.policy import PolicyEngine
from guardagent.registry import build_registry
from guardagent.runtime import AgentRuntime
from guardagent.services import MockBusinessService

#: Default location of the runtime audit log (gitignored ``*.audit.jsonl``).
DEFAULT_AUDIT_PATH = "audit/runs.audit.jsonl"
#: Default location of the synthetic business database (regenerable via datagen).
DEFAULT_BUSINESS_DB = "data/business.db"


@dataclass
class GuardAgentStack:
    """A runtime plus the closable resources it owns."""

    runtime: AgentRuntime
    store: SqliteApprovalStore
    services: MockBusinessService
    checkpointer: SqliteSaver
    config: PolicyConfig

    def close(self) -> None:
        for resource in (self.services, self.store):
            with contextlib.suppress(Exception):  # best-effort cleanup
                resource.close()
        conn = getattr(self.checkpointer, "conn", None)
        if conn is not None:
            with contextlib.suppress(Exception):  # best-effort cleanup
                conn.close()


def build_checkpointer(state_db: str | Path) -> SqliteSaver:
    """A ``SqliteSaver`` on ``state.db`` (created on first use if absent)."""
    conn = sqlite3.connect(str(state_db), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver


def build_llm(config: PolicyConfig) -> LLMProvider:
    """The chat provider when configured, else a hard-erroring placeholder.

    The demo's default is the real chat endpoint (``GUARDAGENT_LLM_*`` env).
    When it is not configured we still need *a* provider object so the runtime
    can be built (e.g. to resolve a pending ticket after a restart, which does
    not call the LLM); any actual ``propose`` then fails loudly rather than
    inventing an answer.
    """
    from guardagent.llm.chat import ChatLLM
    from guardagent.prompts import build_system_prompt

    try:
        return ChatLLM.from_env(system_prompt=build_system_prompt(build_registry(config)))
    except LLMError:
        return _UnconfiguredLLM()


class _UnconfiguredLLM(LLMProvider):
    """Placeholder for restart-recovery / terminal-decision contexts.

    Resolving a pending ticket resumes the graph, but a *terminal* decision
    (reject / take_over / timeout) never calls ``propose`` again, so this
    placeholder is enough. A non-terminal decision (approve / reply) would
    reach ``propose`` and then fail loudly — which is the honest behaviour
    when no LLM is configured.
    """

    def propose(self, state):  # type: ignore[no-untyped-def]
        raise LLMError(
            "no chat LLM is configured (GUARDAGENT_LLM_* env); this decision "
            "would require the agent to keep proposing, which is impossible "
            "without a language model"
        )


def build_stack(
    *,
    state_db: str | Path = DEFAULT_STATE_DB,
    business_db: str | Path = DEFAULT_BUSINESS_DB,
    policy_path: str | Path | None = None,
    audit_path: str | Path = DEFAULT_AUDIT_PATH,
    llm: LLMProvider | None = None,
    config: PolicyConfig | None = None,
    today: date | None = None,
) -> GuardAgentStack:
    """Assemble config + registry + services + LLM + persistent runtime."""
    config = config or load_policy(policy_path)
    registry = build_registry(config)
    services = MockBusinessService(business_db)
    engine = PolicyEngine(config, registry, services, today=today)
    store = SqliteApprovalStore(state_db)
    checkpointer = build_checkpointer(state_db)
    runtime = AgentRuntime(
        config=config,
        engine=engine,
        services=services,
        llm=llm if llm is not None else build_llm(config),
        audit_path=audit_path,
        approvals=store,
        checkpointer=checkpointer,
        today=today,
    )
    return GuardAgentStack(
        runtime=runtime, store=store, services=services, checkpointer=checkpointer, config=config
    )
