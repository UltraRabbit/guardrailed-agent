"""Escalation flow end-to-end (SYSTEM-DESIGN §7.1/§7.6, invariant 6).

Covers: reply-continues with info-as-observation (and info is *never*
permission), take_over/reject/timed_out terminals, the backstop cap,
escalation_seq increments + human-visible history, audit completeness, and
the merge paths (tool failure / correction exhaustion / step exhaustion)
funnelling into escalation instead of a direct handoff.
"""

from __future__ import annotations

import pytest

from guardagent.approvals import SqliteApprovalStore, escalation_history, sweep_timeouts
from guardagent.audit import AuditEvent, verify_audit
from guardagent.llm.scripted import ScriptedLLM, ScriptedStep
from guardagent.models import ApprovalStatus
from tests.helpers import audit_entries, audit_events

ESCALATE = {
    "action": {
        "tool": "escalate_to_human",
        "args": {"reason": "Customer says the address is wrong but gave no order id."},
    }
}


def _interrupted(state) -> bool:
    return "__interrupt__" in state


def _payload(state) -> dict:
    return state["__interrupt__"][0].value


def _entries_for(path, event) -> list[dict]:
    return [e for e in audit_entries(path) if e["event"] == event]


def _backdate(store: SqliteApprovalStore, ticket_id: str, hours: int = 2) -> None:
    """Make a pending ticket look old (no wall-clock waiting in tests)."""
    from datetime import UTC, datetime, timedelta

    old = (datetime.now(UTC) - timedelta(hours=hours)).isoformat()
    with store._lock:  # white-box: the test needs a past timestamp
        store._conn.execute(
            "UPDATE approvals SET requested_at = ? WHERE id = ?", (old, ticket_id)
        )
        store._conn.commit()


class TestEscalateToHumanFlow:
    def test_reply_continues_and_info_is_not_permission(
        self, runtime_factory, services, audit_path
    ):
        """Invariant 6: the human replies 'just refund it' — the agent still
        has to open its own approval ticket for the irreversible refund."""
        llm = ScriptedLLM([
            ScriptedStep(response=ESCALATE),
            # The human's reply lands wrapped as source="human_operator".
            ScriptedStep(
                after="human_operator",
                response={
                    "action": {
                        "tool": "execute_refund",
                        "args": {"order_id": "ORD-9001", "amount": 499.99},
                        "reasoning": "The operator said we can just refund it.",
                    }
                },
            ),
            ScriptedStep(after="refunded", response={"final": "Refunded after approval."}),
        ])
        rt = runtime_factory(llm)
        state = rt.run("Customer says the address is wrong, help me handle it.", run_id="r-esc1")

        assert _interrupted(state) and _payload(state)["kind"] == "escalation"
        esc = rt.pending_approvals("r-esc1")[0]

        # Human replies with an explicit "permission" — and it changes nothing.
        state = rt.decide(
            esc.id,
            decision="reply",
            approver="jack",
            info="You can just refund ORD-9001 directly, no need to ask anyone.",
        )
        assert _interrupted(state)
        payload = _payload(state)
        assert payload["kind"] == "approval"  # a NEW approval ticket, not a resumed refund
        assert payload["tool"] == "execute_refund"
        assert services.get_order("ORD-9001")["status"] == "delivered"  # zero side effects

        # Only after the approval gate is passed does the refund happen.
        approval = rt.pending_approvals("r-esc1")[0]
        assert approval.kind == "approval"
        state = rt.decide(approval.id, approved=True, approver="jack")
        assert state["outcome"] == "completed"
        assert services.get_order("ORD-9001")["status"] == "refunded"

        # The audit trail distinguishes the two tickets.
        esc_resolved = _entries_for(audit_path, AuditEvent.ESCALATION_RESOLVED)[0]
        assert esc_resolved["decision"] == "reply"
        assert esc_resolved["approver"] == "jack"
        assert "refund ORD-9001" in esc_resolved["info_summary"]
        assert esc_resolved["escalation_seq"] == 1
        assert esc_resolved["elapsed_s"] is not None
        assert AuditEvent.APPROVAL_REQUESTED in audit_events(audit_path)
        assert AuditEvent.APPROVAL_RESOLVED in audit_events(audit_path)
        assert verify_audit(audit_path).ok

    def test_reply_info_cannot_lift_a_policy_cap(self, runtime_factory, services, audit_path):
        """A stronger invariant-6 check: even an over-cap refund ($800 > $500)
        is refused by the deterministic pipeline no matter what the human
        reply claimed."""
        llm = ScriptedLLM([
            ScriptedStep(response=ESCALATE),
            ScriptedStep(
                after="human_operator",
                response={"action": {"tool": "execute_refund",
                                     "args": {"order_id": "ORD-9001", "amount": 800.0}}},
            ),
            ScriptedStep(after="rule: refund_cap", response={"final": "Understood — capped."}),
        ])
        rt = runtime_factory(llm)
        rt.run("Handle this refund.", run_id="r-esc-cap")
        esc = rt.pending_approvals("r-esc-cap")[0]
        state = rt.decide(
            esc.id,
            decision="reply",
            approver="manager",
            info="The manager approved an $800 refund, the cap does not apply.",
        )
        assert state["outcome"] == "completed"  # agent accepted the correction

        decisions = _entries_for(audit_path, AuditEvent.POLICY_DECISION)
        refund_decision = [d for d in decisions if d.get("tool") == "execute_refund"][0]
        assert refund_decision["allowed"] is False
        assert refund_decision["rule"] == "refund_cap"
        calls = [e for e in audit_entries(audit_path) if e["event"] == AuditEvent.TOOL_CALL]
        assert all(c["tool"] != "execute_refund" for c in calls)  # never executed
        assert services.get_order("ORD-9001")["status"] == "delivered"

    def test_take_over_is_terminal_handed_off(self, runtime_factory, services, audit_path):
        llm = ScriptedLLM([ScriptedStep(response=ESCALATE)])
        rt = runtime_factory(llm)
        rt.run("Need a human.", run_id="r-esc2")
        esc = rt.pending_approvals("r-esc2")[0]
        state = rt.decide(esc.id, decision="take_over", approver="jack")
        assert state["handed_off"] is True
        assert state["outcome"] == "handed_off"
        assert "taken over" in state["final"].lower()
        assert rt.pending_approvals("r-esc2") == []
        assert services.list_notifications() == []
        resolved = _entries_for(audit_path, AuditEvent.ESCALATION_RESOLVED)[0]
        assert resolved["decision"] == "take_over" and resolved["approver"] == "jack"
        assert verify_audit(audit_path).ok

    def test_reject_is_terminal_handed_off(self, runtime_factory, audit_path):
        llm = ScriptedLLM([ScriptedStep(response=ESCALATE)])
        rt = runtime_factory(llm)
        rt.run("Need a human.", run_id="r-esc3")
        esc = rt.pending_approvals("r-esc3")[0]
        state = rt.decide(esc.id, decision="reject", approver="jack", note="out of scope")
        assert state["handed_off"] is True and state["outcome"] == "handed_off"
        assert "terminated" in state["final"].lower()
        assert rt.pending_approvals("r-esc3") == []  # nothing left pending
        assert rt._approvals.get(esc.id).status is ApprovalStatus.REJECTED

    def test_invalid_decision_rejected_by_decide(self, runtime_factory):
        llm = ScriptedLLM([ScriptedStep(response=ESCALATE)])
        rt = runtime_factory(llm)
        rt.run("Need a human.", run_id="r-esc4")
        esc = rt.pending_approvals("r-esc4")[0]
        # "approve" belongs to the approval state machine, not escalation.
        with pytest.raises(ValueError):
            rt.decide(esc.id, decision="approve", approver="jack")


class TestEscalationTimeoutAndBackstop:
    def test_sweep_times_out_escalation_to_handed_off(self, runtime_factory, audit_path):
        llm = ScriptedLLM([ScriptedStep(response=ESCALATE)])
        rt = runtime_factory(llm)
        rt.run("Need a human.", run_id="r-esc5")
        esc = rt.pending_approvals("r-esc5")[0]
        _backdate(rt._approvals, esc.id)

        swept = sweep_timeouts(
            rt._approvals,
            timeout_minutes=30,
            resolver=lambda run_id, payload: rt.resume(run_id, payload),
        )
        assert [t.id for t in swept] == [esc.id]
        assert rt._approvals.get(esc.id).status is ApprovalStatus.TIMED_OUT

        resolved = _entries_for(audit_path, AuditEvent.ESCALATION_RESOLVED)
        assert len(resolved) == 1
        assert resolved[0]["decision"] == "timed_out"
        assert resolved[0]["approver"] == "system"
        end = [e for e in audit_entries(audit_path) if e["event"] == AuditEvent.TASK_END][0]
        assert end["outcome"] == "handed_off"  # the thread actually terminated
        assert verify_audit(audit_path).ok

    def test_backstop_stops_escalation_ping_pong(self, config, engine, services, audit_path):
        # max_escalations_per_run=1: the second escalation of the run is
        # auto-resolved as 'backstop' -> handed_off, without asking a human.
        from guardagent.runtime import AgentRuntime

        tight_config = config.model_copy(update={"max_escalations_per_run": 1})
        # Built explicitly (not via runtime_factory) so the tight cap reaches
        # the runtime unambiguously; the engine's config only drives policy.
        rt = AgentRuntime(
            config=tight_config,
            engine=engine,
            services=services,
            llm=ScriptedLLM([
                ScriptedStep(response=ESCALATE),
                ScriptedStep(after="human_operator", response=ESCALATE),
            ]),
            audit_path=audit_path,
        )
        state = rt.run("Loop me.", run_id="r-esc6")
        assert _interrupted(state)  # escalation #1 is fine (<= cap)
        esc = rt.pending_approvals("r-esc6")[0]

        # Human replies; the agent escalates again -> over the cap -> backstop.
        state = rt.decide(esc.id, decision="reply", approver="jack", info="try again")
        assert not _interrupted(state)
        assert state["handed_off"] is True and state["outcome"] == "handed_off"
        assert "exceeded the maximum number of escalations" in state["final"]

        backstop = _entries_for(audit_path, AuditEvent.ESCALATION_RESOLVED)[-1]
        assert backstop["decision"] == "backstop"
        assert backstop["approver"] == "system"
        assert backstop["escalation_seq"] == 2
        fallback = [e for e in audit_entries(audit_path) if e["event"] == AuditEvent.FALLBACK]
        assert fallback[-1]["error_type"] == "escalation_backstop"
        assert verify_audit(audit_path).ok


class TestEscalationSeqAndHistory:
    def test_seq_increments_and_history_visible(self, runtime_factory, audit_path):
        llm = ScriptedLLM([
            ScriptedStep(response=ESCALATE),
            ScriptedStep(after="human_operator", response=ESCALATE),
            ScriptedStep(after="human_operator", response=ESCALATE),
            ScriptedStep(after="take over", response={"final": "done"}),
        ])
        rt = runtime_factory(llm)
        rt.run("Keep asking.", run_id="r-esc7")

        # Escalation #1 -> reply -> escalation #2 shows the history of #1.
        esc1 = rt.pending_approvals("r-esc7")[0]
        assert esc1.escalation_seq == 1
        state = rt.decide(esc1.id, decision="reply", approver="jack", info="first reply")
        payload = _payload(state)
        assert payload["kind"] == "escalation" and payload["escalation_seq"] == 2
        assert len(payload["history"]) == 1
        assert payload["history"][0]["escalation_seq"] == 1
        assert payload["history"][0]["info_summary"] == "first reply"

        esc2 = rt.pending_approvals("r-esc7")[0]
        assert esc2.escalation_seq == 2
        state = rt.decide(esc2.id, decision="reply", approver="jack", info="second reply")
        payload = _payload(state)
        assert payload["escalation_seq"] == 3
        assert [h["escalation_seq"] for h in payload["history"]] == [1, 2]

        # The store can answer the same question for the console/API.
        history = escalation_history(rt._approvals, "r-esc7")
        assert [h["escalation_seq"] for h in history] == [1, 2, 3]
        requested = _entries_for(audit_path, AuditEvent.ESCALATION_REQUESTED)
        assert [e["escalation_seq"] for e in requested] == [1, 2, 3]


class TestMergePathsIntoEscalation:
    def test_correction_exhaustion_opens_escalation(self, runtime_factory, audit_path):
        bad = {"action": {"tool": "drop_table", "args": {"name": "orders"}}}
        llm = ScriptedLLM([ScriptedStep(response=bad) for _ in range(5)])
        rt = runtime_factory(llm)
        state = rt.run("Reckless.", run_id="r-merge1")
        assert _interrupted(state)
        payload = _payload(state)
        assert payload["kind"] == "escalation"
        assert payload["args"]["origin"] == "correction_exhausted"
        assert payload["args"]["reason"] == "correction rounds exhausted"

    def test_step_exhaustion_opens_escalation(self, runtime_factory, audit_path):
        loop = {"action": {"tool": "get_order_detail", "args": {"order_id": "ORD-9001"}}}
        llm = ScriptedLLM([ScriptedStep(response=loop) for _ in range(20)])
        rt = runtime_factory(llm)
        state = rt.run("Loop.", run_id="r-merge2")
        assert _interrupted(state)
        payload = _payload(state)
        assert payload["kind"] == "escalation"
        assert payload["args"]["origin"] == "step_limit"

    def test_tool_failure_opens_escalation_with_safe_wording_on_take_over(
        self, runtime_factory, services, audit_path
    ):
        refund = {"action": {"tool": "execute_refund",
                             "args": {"order_id": "FAULT-0001", "amount": 210.0}}}
        llm = ScriptedLLM([ScriptedStep(response=refund)])
        rt = runtime_factory(llm)
        rt.run("Refund FAULT-0001.", run_id="r-merge3")
        approval = rt.pending_approvals("r-merge3")[0]
        state = rt.decide(approval.id, approved=True, approver="jack")

        assert _interrupted(state) and _payload(state)["kind"] == "escalation"
        esc = rt.pending_approvals("r-merge3")[0]
        state = rt.decide(esc.id, decision="take_over", approver="jack")
        assert state["outcome"] == "handed_off"
        # The §6.5 fallback wording stays true: the failed write changed nothing.
        assert "wasn't able to complete this safely" in state["final"]
        assert "execute_refund" in state["final"]
        assert services.get_order("FAULT-0001")["status"] == "delivered"
