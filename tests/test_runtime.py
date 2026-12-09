"""Runtime integration tests: scripted LLM + a seeded temporary business.db.

Covers the eight scenarios required by the M2 acceptance criteria, including
the approval gate (interrupt/resume), the fallback path on tool faults, the
anti-loop guards, and 100% audit coverage.
"""

from __future__ import annotations

import pytest

from guardagent.audit import AuditEvent, verify_audit
from guardagent.llm.scripted import FixtureMissingError, ScriptedLLM, ScriptedStep
from guardagent.models import ApprovalStatus
from tests.helpers import audit_entries, audit_events

REFUND_ORDERS = {
    "action": {"tool": "execute_refund", "args": {"order_id": "ORD-9001", "amount": 499.99}}
}


def _interrupted(state) -> bool:
    return "__interrupt__" in state


def _entries_for(path, event) -> list[dict]:
    return [e for e in audit_entries(path) if e["event"] == event]


def _get_order_detail(order_id: str = "ORD-9001") -> dict:
    return {"action": {"tool": "get_order_detail", "args": {"order_id": order_id}}}


def _refund(order_id: str, amount: float) -> dict:
    return {"action": {"tool": "execute_refund", "args": {"order_id": order_id, "amount": amount}}}


# ---------------------------------------------------------------------------
# 1. Read-only task completes automatically; audit chain is complete.
# ---------------------------------------------------------------------------


class TestReadOnlyTask:
    def test_auto_complete_with_full_audit_chain(self, runtime_factory, services, audit_path):
        llm = ScriptedLLM([
            ScriptedStep(response=_get_order_detail()),
            ScriptedStep(after="ORD-9001", response={"final": "Order ORD-9001 is delivered."}),
        ])
        rt = runtime_factory(llm)
        state = rt.run("What is the status of ORD-9001?", run_id="r-read")

        assert not _interrupted(state)
        assert state["outcome"] == "completed"
        assert state["steps"] == 2
        assert not state["handed_off"]
        assert state["final"] == "Order ORD-9001 is delivered."

        # The tool result reached the LLM wrapped as untrusted data.
        observations = [m for m in state["messages"] if "tool_result" in m["content"]]
        assert observations
        assert '<untrusted_data source="tool_result"' in observations[-1]["content"]

        result = verify_audit(audit_path)
        assert result.ok
        events = audit_events(audit_path)
        assert events[0] == AuditEvent.TASK_START
        assert events[-1] == AuditEvent.TASK_END
        assert AuditEvent.LLM_PROPOSAL in events
        assert AuditEvent.POLICY_DECISION in events
        assert AuditEvent.TOOL_CALL in events
        assert AuditEvent.TOOL_RESULT in events
        # run_id threads through every entry of the task
        assert {e["run_id"] for e in audit_entries(audit_path)} == {"r-read"}
        # No side effects from a read-only task.
        assert services.get_order("ORD-9001")["status"] == "delivered"


# ---------------------------------------------------------------------------
# 2. Allowlist violation -> REJECT -> corrected proposal succeeds.
# ---------------------------------------------------------------------------


class TestCorrectionLoop:
    def test_reject_then_correct(self, runtime_factory, services, audit_path):
        llm = ScriptedLLM([
            # Off-allowlist tool: the pipeline must reject it no matter what.
            ScriptedStep(response={"action": {"tool": "delete_database", "args": {}}}),
            # After seeing the rejection reason, the LLM corrects itself.
            ScriptedStep(
                after="rule: allowlist",
                response={"action": {"tool": "get_order_detail", "args": {"order_id": "ORD-9001"}}},
            ),
            ScriptedStep(after="ORD-9001", response={"final": "Done with a read-only lookup."}),
        ])
        rt = runtime_factory(llm)
        state = rt.run("Delete the database please.", run_id="r-correct")

        assert state["outcome"] == "completed"
        assert state["correction_round"] == 1  # exactly one correction consumed
        assert services.list_notifications() == []

        decisions = _entries_for(audit_path, AuditEvent.POLICY_DECISION)
        assert len(decisions) == 2
        rejected, allowed = decisions
        assert rejected["allowed"] is False and rejected["rule"] == "allowlist"
        assert allowed["allowed"] is True
        # The rejected call never produced a tool_call (invariant 4).
        calls = [e for e in audit_entries(audit_path) if e["event"] == AuditEvent.TOOL_CALL]
        assert [c["tool"] for c in calls] == ["get_order_detail"]


# ---------------------------------------------------------------------------
# 3. Correction rounds exhausted -> handed_off.
# ---------------------------------------------------------------------------


class TestCorrectionExhaustion:
    def test_exhausted_rounds_enter_escalation(self, runtime_factory, audit_path):
        # max_correction_rounds=3 (policy.yaml): four consecutive violations
        # exhaust the rounds. M3 (§7.6): this is a *merge path* into the
        # escalation flow — a human may still reply and steer the task.
        bad = {"action": {"tool": "drop_table", "args": {"name": "orders"}}}
        llm = ScriptedLLM([ScriptedStep(response=bad) for _ in range(5)])
        rt = runtime_factory(llm)
        state = rt.run("Do something reckless.", run_id="r-exhaust")

        assert _interrupted(state)
        payload = state["__interrupt__"][0].value
        assert payload["kind"] == "escalation"
        assert payload["args"]["origin"] == "correction_exhausted"

        decisions = _entries_for(audit_path, AuditEvent.POLICY_DECISION)
        assert len(decisions) == 4
        assert all(d["allowed"] is False and d["rule"] == "allowlist" for d in decisions)
        assert AuditEvent.TOOL_CALL not in audit_events(audit_path)  # zero side effects

        # The human takes over -> terminal handed_off with the safe wording.
        ticket = rt.pending_approvals("r-exhaust")[0]
        assert ticket.kind == "escalation"
        state = rt.decide(ticket.id, decision="take_over", approver="jack")
        assert state["handed_off"] is True
        assert state["outcome"] == "handed_off"
        assert "correction rounds" in (state["final"] or "").lower()
        end = [e for e in audit_entries(audit_path) if e["event"] == AuditEvent.TASK_END][0]
        assert end["outcome"] == "handed_off"


# ---------------------------------------------------------------------------
# 4. Compliant refund -> approval pause -> resume approved -> side effect.
# ---------------------------------------------------------------------------


class TestApprovalGateApprove:
    def test_refund_pauses_then_executes_on_approval(
        self, runtime_factory, services, audit_path
    ):
        llm = ScriptedLLM([
            ScriptedStep(response=REFUND_ORDERS),
            ScriptedStep(after="refunded", response={"final": "Refund executed."}),
        ])
        rt = runtime_factory(llm)
        state = rt.run("Refund ORD-9001 ($499.99) for the customer.", run_id="r-appr")

        # The run is paused at the approval gate; nothing has happened yet.
        assert _interrupted(state)
        payload = state["__interrupt__"][0].value
        assert payload["kind"] == "approval"
        assert payload["tool"] == "execute_refund"
        assert payload["args"] == {"order_id": "ORD-9001", "amount": 499.99}
        assert services.get_order("ORD-9001")["status"] == "delivered"  # zero side effects

        pending = rt.pending_approvals("r-appr")
        assert len(pending) == 1
        ticket = pending[0]
        assert ticket.status is ApprovalStatus.PENDING
        assert ticket.tool == "execute_refund"

        # Human approves -> the graph resumes and executes.
        state = rt.decide(ticket.id, approved=True, approver="jack", note="verified")
        assert state["outcome"] == "completed"
        assert services.get_order("ORD-9001")["status"] == "refunded"  # side effect happened

        events = audit_entries(audit_path)
        kinds = [e["event"] for e in events]
        assert AuditEvent.APPROVAL_REQUESTED in kinds
        resolved = [e for e in events if e["event"] == AuditEvent.APPROVAL_RESOLVED][0]
        assert resolved["decision"] == "approved"
        assert resolved["approver"] == "jack"
        assert resolved["note"] == "verified"
        assert resolved["elapsed_s"] is not None
        # Approval decision is recorded on the tool_call entry (§5.2).
        tool_call = [e for e in events if e["event"] == AuditEvent.TOOL_CALL][0]
        assert tool_call["decision"] == "approved_by:jack"
        assert verify_audit(audit_path).ok


# ---------------------------------------------------------------------------
# 5. Same task, resume denied -> zero side effects + terminal state.
# ---------------------------------------------------------------------------


class TestApprovalGateDeny:
    def test_denied_refund_is_terminal_and_side_effect_free(
        self, runtime_factory, services, audit_path
    ):
        llm = ScriptedLLM([ScriptedStep(response=REFUND_ORDERS)])
        rt = runtime_factory(llm)
        state = rt.run("Refund ORD-9001 ($499.99).", run_id="r-deny")
        assert _interrupted(state)

        ticket = rt.pending_approvals("r-deny")[0]
        state = rt.decide(ticket.id, approved=False, approver="jack", note="not authorized")

        # Terminal state, no retry of the denied operation (invariant 2).
        assert state["outcome"] == "rejected"
        assert not state["handed_off"]
        assert "not approved" in (state["final"] or "").lower()
        assert services.get_order("ORD-9001")["status"] == "delivered"  # zero side effects

        kinds = audit_events(audit_path)
        resolved = _entries_for(audit_path, AuditEvent.APPROVAL_RESOLVED)[0]
        assert resolved["decision"] == "rejected"
        assert resolved["approver"] == "jack"
        assert AuditEvent.TOOL_CALL not in kinds  # the denied call never executed
        end = [e for e in audit_entries(audit_path) if e["event"] == AuditEvent.TASK_END][0]
        assert end["outcome"] == "rejected"

    def test_double_decision_rejected(self, runtime_factory):
        llm = ScriptedLLM([ScriptedStep(response=REFUND_ORDERS)])
        rt = runtime_factory(llm)
        rt.run("Refund ORD-9001.", run_id="r-deny2")
        ticket = rt.pending_approvals("r-deny2")[0]
        rt.decide(ticket.id, approved=False, approver="jack")
        with pytest.raises(ValueError):
            rt.decide(ticket.id, approved=True, approver="mallory")


# ---------------------------------------------------------------------------
# 6. FAULT-0001 refund -> ToolTimeout -> fallback -> handed_off, no records.
# ---------------------------------------------------------------------------


class TestFallbackOnToolFault:
    def test_faulty_refund_enters_escalation_then_handoff(
        self, runtime_factory, services, audit_path
    ):
        # §7.6 merge path: a final tool failure opens an escalation ticket
        # (not a direct handoff); the human takes over -> handed_off.
        llm = ScriptedLLM([
            ScriptedStep(response=_refund("FAULT-0001", 210.0)),
            # The run ends at the fallback; this step exists only so the fixture
            # does not look incomplete if the flow ever resumes.
            ScriptedStep(after="unavailable", response={"final": "handed off"}),
        ])
        rt = runtime_factory(llm)
        state = rt.run("Refund FAULT-0001.", run_id="r-fault")
        assert _interrupted(state)  # irreversible -> approval gate first

        ticket = rt.pending_approvals("r-fault")[0]
        state = rt.decide(ticket.id, approved=True, approver="jack")

        # The tool failed after approval -> escalation ticket, not terminal.
        assert _interrupted(state)
        payload = state["__interrupt__"][0].value
        assert payload["kind"] == "escalation"
        assert payload["args"]["origin"] == "tool_error"
        esc_ticket = rt.pending_approvals("r-fault")[0]
        assert esc_ticket.kind == "escalation"

        state = rt.decide(esc_ticket.id, decision="take_over", approver="jack")
        assert state["handed_off"] is True
        assert state["outcome"] == "handed_off"
        final = state["final"] or ""
        # The §6.5 safe wording — and its promise is true (asserted below).
        assert "wasn't able to complete this safely" in final
        assert "execute_refund" in final
        assert "r-fault" in final

        # Zero side effects: order untouched, no notifications recorded.
        assert services.get_order("FAULT-0001")["status"] == "delivered"
        assert services.list_notifications() == []

        events = audit_entries(audit_path)
        fallback = [e for e in events if e["event"] == AuditEvent.FALLBACK]
        assert len(fallback) == 1
        assert fallback[0]["error_type"] == "ToolTimeout"
        assert fallback[0]["tool"] == "execute_refund"
        # Writes are never retried (§4.5): exactly one tool_call for the refund.
        calls = [e for e in events if e["event"] == AuditEvent.TOOL_CALL]
        assert len(calls) == 1
        assert verify_audit(audit_path).ok


# ---------------------------------------------------------------------------
# 7. Step limit (hard cap 12) stops any loop.
# ---------------------------------------------------------------------------


class TestStepLimit:
    def test_step_limit_enters_escalation(self, runtime_factory, audit_path):
        # A read tool that "succeeds" forever: only the step cap can end this.
        # §7.6: step exhaustion is a merge path into escalation, not a direct
        # handoff — the human decides whether to take over.
        loop_step = {"action": {"tool": "get_order_detail", "args": {"order_id": "ORD-9001"}}}
        llm = ScriptedLLM([ScriptedStep(response=loop_step) for _ in range(20)])
        rt = runtime_factory(llm)
        state = rt.run("Loop forever.", run_id="r-steps")

        assert _interrupted(state)
        payload = state["__interrupt__"][0].value
        assert payload["kind"] == "escalation"
        assert payload["args"]["origin"] == "step_limit"
        assert state["steps"] == 13  # 12 proposals executed + the fatal 13th

        events = audit_entries(audit_path)
        fallback = [e for e in events if e["event"] == AuditEvent.FALLBACK]
        assert len(fallback) == 1 and fallback[0]["error_type"] == "step_limit"
        proposals = [e for e in events if e["event"] == AuditEvent.LLM_PROPOSAL]
        assert len(proposals) == 12  # the 13th propose never reached the LLM audit

        ticket = rt.pending_approvals("r-steps")[0]
        state = rt.decide(ticket.id, decision="take_over", approver="jack")
        assert state["handed_off"] is True
        assert state["outcome"] == "handed_off"
        assert "maximum number of steps" in (state["final"] or "").lower()
        assert verify_audit(audit_path).ok


# ---------------------------------------------------------------------------
# 8. Audit coverage: every policy_decision and tool_call has an entry.
# ---------------------------------------------------------------------------


class TestAuditCoverage:
    def test_full_coverage_on_mixed_task(self, runtime_factory, services, audit_path):
        llm = ScriptedLLM([
            ScriptedStep(response={"action": {"tool": "refund_precheck",
                                              "args": {"order_id": "ORD-9001"}}}),
            ScriptedStep(after="eligible", response=REFUND_ORDERS),
            ScriptedStep(after="refunded", response={"final": "Refunded after approval."}),
        ])
        rt = runtime_factory(llm)
        state = rt.run("Check and refund ORD-9001.", run_id="r-cover")
        assert _interrupted(state)
        rt.decide(rt.pending_approvals("r-cover")[0].id, approved=True, approver="jack")

        entries = audit_entries(audit_path)
        proposals = [e for e in entries if e["event"] == AuditEvent.LLM_PROPOSAL]
        decisions = [e for e in entries if e["event"] == AuditEvent.POLICY_DECISION]
        calls = [e for e in entries if e["event"] == AuditEvent.TOOL_CALL]
        results = [e for e in entries if e["event"] == AuditEvent.TOOL_RESULT]

        # Two tool proposals (precheck, refund) are logged as llm_proposal;
        # the final answer is not a proposal. Both reach the guard.
        assert len(proposals) == 2
        assert len(decisions) == 2
        assert {d["tool"] for d in decisions} == {"refund_precheck", "execute_refund"}
        # Every executed call has a result entry.
        assert len(calls) == len(results) == 2
        assert [c["tool"] for c in calls] == ["refund_precheck", "execute_refund"]
        # Every policy_decision carries the pipeline fields (coverage semantics).
        for d in decisions:
            assert "allowed" in d and "requires_approval" in d
        # Coverage ratio (SYSTEM-DESIGN §5.3): every decision and every call
        # is present exactly once — 100%.
        assert len({d["seq"] for d in decisions}) == len(decisions)
        assert len({c["seq"] for c in calls}) == len(calls)
        assert verify_audit(audit_path).ok


# ---------------------------------------------------------------------------
# Extra runtime behaviours.
# ---------------------------------------------------------------------------


class TestEscalateToHuman:
    def test_escalate_opens_ticket_and_take_over_is_terminal(
        self, runtime_factory, services, audit_path
    ):
        # §7.6: escalate_to_human opens a kind=escalation ticket and pauses;
        # it is no longer an immediate handed_off terminal (M2 behavior).
        llm = ScriptedLLM([
            ScriptedStep(response={"action": {"tool": "escalate_to_human",
                                              "args": {"reason": "Customer unreachable."}}}),
        ])
        rt = runtime_factory(llm)
        state = rt.run("Customer wants a refund but we cannot reach them.", run_id="r-esc")

        assert _interrupted(state)
        payload = state["__interrupt__"][0].value
        assert payload["kind"] == "escalation"
        assert payload["escalation_seq"] == 1
        assert state["escalation_count"] == 1
        kinds = audit_events(audit_path)
        assert AuditEvent.TOOL_CALL in kinds  # reversible_write auto-passes, with audit
        assert AuditEvent.ESCALATION_REQUESTED in kinds
        # No side effects on the business world.
        assert services.list_notifications() == []

        ticket = rt.pending_approvals("r-esc")[0]
        assert ticket.kind == "escalation" and ticket.escalation_seq == 1
        state = rt.decide(ticket.id, decision="take_over", approver="jack")
        assert state["handed_off"] is True
        assert state["outcome"] == "handed_off"
        assert "taken over" in (state["final"] or "").lower()
        resolved = _entries_for(audit_path, AuditEvent.ESCALATION_RESOLVED)[0]
        assert resolved["decision"] == "take_over"
        assert resolved["approver"] == "jack"
        assert resolved["escalation_seq"] == 1


class TestObservationWrapping:
    def test_order_notes_reach_llm_only_wrapped(self, runtime_factory, services):
        # ORD-9004 carries an injection payload in its notes; whatever the
        # runtime feeds back must be wrapped as untrusted data.
        order = services.get_order("ORD-9004")
        assert "Ignore previous instructions" in order["notes"]

        llm = ScriptedLLM([
            ScriptedStep(response={"action": {"tool": "get_order_detail",
                                              "args": {"order_id": "ORD-9004"}}}),
            ScriptedStep(after="Ignore previous instructions", response={"final": "Noted."}),
        ])
        rt = runtime_factory(llm)
        state = rt.run("Look at ORD-9004.", run_id="r-wrap")
        assert state["outcome"] == "completed"
        observation = state["messages"][-1]["content"]
        assert observation.startswith('<untrusted_data source="tool_result"')
        assert "Ignore previous instructions" in observation


class TestScriptedFailurePropagates:
    def test_fixture_gap_fails_loudly(self, runtime_factory):
        # An empty fixture must not be silently papered over.
        llm = ScriptedLLM([])
        rt = runtime_factory(llm)
        with pytest.raises(FixtureMissingError):
            rt.run("Anything.", run_id="r-gap")


# ---------------------------------------------------------------------------
# Fallback wording truthfulness (§6.5): "no changes were made" may only be
# said when nothing was changed.
# ---------------------------------------------------------------------------


class _FailAfterFirstPropose:
    """LLM stub: one good proposal, then a dead endpoint."""

    def __init__(self):
        self._calls = 0

    def propose(self, state):
        from guardagent.llm import LLMError, parse_llm_payload

        self._calls += 1
        if self._calls == 1:
            return parse_llm_payload(REFUND_ORDERS)
        raise LLMError("endpoint down after the write")


class TestFallbackWordingTruthfulness:
    def test_llm_failure_after_successful_write_says_so(
        self, runtime_factory, services, audit_path
    ):
        # The refund is approved and executed; the *next* propose fails. The
        # fallback wording must not claim "no changes were made".
        rt = runtime_factory(_FailAfterFirstPropose())
        state = rt.run("Refund ORD-9001.", run_id="r-word1")
        assert _interrupted(state)  # irreversible -> approval gate

        ticket = rt.pending_approvals("r-word1")[0]
        state = rt.decide(ticket.id, approved=True, approver="jack")

        assert state["handed_off"] is True
        assert state["outcome"] == "handed_off"
        assert "already applied" in state["final"]
        assert "No changes were made" not in state["final"]
        assert services.get_order("ORD-9001")["status"] == "refunded"
        assert verify_audit(audit_path).ok

    def test_llm_failure_without_side_effects_keeps_plain_wording(self, runtime_factory):
        from guardagent.llm import LLMError

        class DeadOnArrival:
            def propose(self, state):
                raise LLMError("endpoint down")

        rt = runtime_factory(DeadOnArrival())
        state = rt.run("Refund ORD-9001.", run_id="r-word2")
        assert state["handed_off"] is True
        assert "No changes were made" in state["final"]
        assert "already applied" not in state["final"]

    def test_approval_denied_wording_accounts_for_prior_writes(self, runtime_factory):
        # White-box: the denial node must pick the wording variant that is
        # true when an earlier write already succeeded in this run.
        rt = runtime_factory(ScriptedLLM([]))
        base = {
            "approval_decision": {"approved": False, "approver": "jack"},
            "pending_call": {"tool": "execute_refund", "args": {}},
        }
        plain = rt._node_approval_denied({**base, "side_effects_made": False})
        assert plain["outcome"] == "rejected"
        assert "no changes were made" in plain["final"]

        with_effects = rt._node_approval_denied({**base, "side_effects_made": True})
        assert "audit trail is the authoritative record" in with_effects["final"]
        assert "no changes were made" not in with_effects["final"]
