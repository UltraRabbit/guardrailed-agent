"""Restart recovery (SYSTEM-DESIGN §7.4) — the "production-grade" demo.

A run pauses at an approval/escalation gate; the runtime that opened it is
thrown away (simulating a killed process); a *new* runtime instance — new
``SqliteSaver`` connection, new ``SqliteApprovalStore`` on the same ``state.db``
file, new audit writer — sees the pending ticket, resolves it, and the graph
resumes from the checkpoint to completion. The hash-chained audit keeps
chaining across the restart and still verifies.
"""

from __future__ import annotations

import sqlite3
from datetime import date

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

from guardagent.approvals import SqliteApprovalStore
from guardagent.audit import verify_audit
from guardagent.llm.scripted import ScriptedLLM, ScriptedStep
from guardagent.runtime import AgentRuntime
from tests.helpers import audit_events

REFUND_TASK = "Refund ORD-9001 ($499.99), the customer changed their mind."
ESCALATE_TASK = "Customer says the address is wrong, help me handle it."

# Step matchers make the post-resume flow deterministic: step 1 only matches
# while the last message is still the task; after the gate resumes and the
# tool result lands, step 2 (matched on the observation) takes over.
REFUND_SCRIPT = [
    {
        "response": {"action": {"tool": "execute_refund",
                                "args": {"order_id": "ORD-9001", "amount": 499.99}}},
        "after": REFUND_TASK,
    },
    {"response": {"final": "Refund executed."}, "after": "refunded"},
]
ESCALATE_SCRIPT = [
    {
        "response": {"action": {"tool": "escalate_to_human",
                                "args": {"reason": "Missing order id."}}},
        "after": ESCALATE_TASK,
    },
    {"response": {"final": "Handled with the human's information."}, "after": "human_operator"},
]


def _interrupted(state) -> bool:
    return "__interrupt__" in state


@pytest.fixture
def state_db(tmp_path):
    return tmp_path / "state.db"


def _fresh_runtime(config, engine, services, audit_path, state_db, script) -> AgentRuntime:
    """A runtime as if the process had just started: new saver, new store."""
    saver = SqliteSaver(sqlite3.connect(state_db, check_same_thread=False))
    saver.setup()
    return AgentRuntime(
        config=config,
        engine=engine,
        services=services,
        llm=ScriptedLLM([ScriptedStep(**step) for step in script]),
        audit_path=audit_path,
        approvals=SqliteApprovalStore(state_db),
        checkpointer=saver,
        today=date.today(),
    )


class TestApprovalRestartRecovery:
    def test_pending_approval_survives_restart(
        self, config, engine, services, audit_path, state_db
    ):
        # -- process 1: run until the approval gate interrupts.
        rt1 = _fresh_runtime(config, engine, services, audit_path, state_db, REFUND_SCRIPT)
        state = rt1.run(REFUND_TASK, run_id="r-restart")
        assert _interrupted(state)
        ticket_id = state["__interrupt__"][0].value["approval_id"]

        # -- process 2 ("after restart"): a brand-new runtime on the same files.
        rt2 = _fresh_runtime(config, engine, services, audit_path, state_db, REFUND_SCRIPT)
        # The pending ticket is visible from the fresh store...
        pending = rt2.pending_approvals("r-restart")
        assert [t.id for t in pending] == [ticket_id]
        # ...and deciding it resumes the graph from the checkpoint.
        state = rt2.decide(ticket_id, approved=True, approver="jack")
        assert not _interrupted(state)
        assert state["outcome"] == "completed"
        assert state["final"] == "Refund executed."
        assert services.get_order("ORD-9001")["status"] == "refunded"

        # The audit chain continued across the restart and still verifies.
        result = verify_audit(audit_path)
        assert result.ok
        events = audit_events(audit_path)
        assert events.count("approval_requested") == 1
        assert events.count("approval_resolved") == 1
        assert events[-1] == "task_end"

    def test_rejected_approval_never_executes_after_restart(
        self, config, engine, services, audit_path, state_db
    ):
        rt1 = _fresh_runtime(config, engine, services, audit_path, state_db, REFUND_SCRIPT)
        state = rt1.run(REFUND_TASK, run_id="r-restart2")
        ticket_id = state["__interrupt__"][0].value["approval_id"]

        rt2 = _fresh_runtime(config, engine, services, audit_path, state_db, REFUND_SCRIPT)
        state = rt2.decide(ticket_id, approved=False, approver="jack", note="no")
        assert state["outcome"] == "rejected"
        assert services.get_order("ORD-9001")["status"] == "delivered"  # zero side effects


class TestEscalationRestartRecovery:
    def test_escalation_reply_survives_restart(
        self, config, engine, services, audit_path, state_db
    ):
        rt1 = _fresh_runtime(config, engine, services, audit_path, state_db, ESCALATE_SCRIPT)
        state = rt1.run(ESCALATE_TASK, run_id="r-restart3")
        assert _interrupted(state)
        payload = state["__interrupt__"][0].value
        assert payload["kind"] == "escalation"
        esc_id = payload["approval_id"]

        # "Restart": reply from a completely new runtime instance.
        rt2 = _fresh_runtime(config, engine, services, audit_path, state_db, ESCALATE_SCRIPT)
        pending = rt2.pending_approvals("r-restart3")
        assert [t.id for t in pending] == [esc_id]

        state = rt2.decide(esc_id, decision="reply", approver="jack", info="The order is ORD-9001.")
        assert not _interrupted(state)
        assert state["outcome"] == "completed"
        assert state["final"] == "Handled with the human's information."
        # The human info entered the context wrapped, and the run finished.
        assert any(
            'source="human_operator"' in m["content"] for m in state["messages"]
        )
        assert verify_audit(audit_path).ok
        events = audit_events(audit_path)
        assert events.count("escalation_requested") == 1
        assert events.count("escalation_resolved") == 1
