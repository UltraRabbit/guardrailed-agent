"""SqliteApprovalStore + sweep_timeouts (M3, SYSTEM-DESIGN §7.1–§7.3).

The in-memory store keeps its own tests in ``test_approvals.py``; here the
SQLite implementation is exercised against real files: CRUD, kind-validated
decisions, persistence across store instances (the restart-recovery seam) and
the timeout sweep with an injectable clock (second-scale timeouts, no waiting).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from guardagent.approvals import (
    SqliteApprovalStore,
    escalation_history,
    sweep_timeouts,
)
from guardagent.models import ApprovalRequest, ApprovalStatus


def _ticket(
    approval_id: str = "apr-1",
    run_id: str = "r-1",
    *,
    kind: str = "approval",
    escalation_seq: int | None = None,
    requested_at: str | None = None,
) -> ApprovalRequest:
    return ApprovalRequest(
        id=approval_id,
        run_id=run_id,
        kind=kind,
        tool="escalate_to_human" if kind == "escalation" else "execute_refund",
        args={"order_id": "ORD-1", "amount": 10.0},
        reasoning="test ticket",
        escalation_seq=escalation_seq,
        requested_at=requested_at or "2026-12-09T10:00:00Z",
    )


@pytest.fixture
def store(tmp_path):
    s = SqliteApprovalStore(tmp_path / "state.db")
    yield s
    s.close()


class TestSqliteStoreCrud:
    def test_create_get_roundtrip(self, store):
        store.create(_ticket())
        ticket = store.get("apr-1")
        assert ticket is not None
        assert ticket.status is ApprovalStatus.PENDING
        assert ticket.args == {"order_id": "ORD-1", "amount": 10.0}
        assert ticket.thread_id == "r-1"  # defaults to run_id (§3.3 layout)
        assert ticket.kind == "approval"

    def test_persists_across_store_instances(self, tmp_path):
        path = tmp_path / "state.db"
        s1 = SqliteApprovalStore(path)
        s1.create(_ticket())
        s1.close()
        # A "new process": a fresh store on the same file sees the ticket.
        s2 = SqliteApprovalStore(path)
        try:
            assert s2.get("apr-1") is not None
            assert [t.id for t in s2.list_pending()] == ["apr-1"]
        finally:
            s2.close()

    def test_duplicate_id_rejected(self, store):
        store.create(_ticket())
        with pytest.raises(ValueError):
            store.create(_ticket())

    def test_resolve_approve_and_reject(self, store):
        store.create(_ticket("apr-1"))
        store.create(_ticket("apr-2"))
        t1 = store.resolve("apr-1", decision="approve", approver="jack", note="ok")
        assert t1.status is ApprovalStatus.APPROVED and t1.approver == "jack"
        t2 = store.resolve("apr-2", decision="reject", approver="jack")
        assert t2.status is ApprovalStatus.REJECTED
        assert store.get("apr-1").decided_at is not None

    def test_resolve_legacy_boolean_spelling(self, store):
        store.create(_ticket())
        ticket = store.resolve("apr-1", approved=True, approver="jack")
        assert ticket.status is ApprovalStatus.APPROVED

    def test_resolve_double_rejected(self, store):
        store.create(_ticket())
        store.resolve("apr-1", decision="approve", approver="a")
        with pytest.raises(ValueError):
            store.resolve("apr-1", decision="reject", approver="b")

    def test_resolve_unknown_id(self, store):
        with pytest.raises(KeyError):
            store.resolve("nope", decision="approve", approver="a")

    def test_decision_validated_against_kind(self, store):
        store.create(_ticket("esc-1", kind="escalation", escalation_seq=1))
        # "approve" is not an escalation decision (the state machines differ).
        with pytest.raises(ValueError):
            store.resolve("esc-1", decision="approve", approver="a")
        ticket = store.resolve("esc-1", decision="reply", approver="a", info="order is ORD-1")
        assert ticket.status is ApprovalStatus.REPLIED
        assert ticket.info == "order is ORD-1"

    def test_take_over_and_timed_out_statuses(self, store):
        store.create(_ticket("esc-1", kind="escalation", escalation_seq=1))
        store.create(_ticket("esc-2", kind="escalation", escalation_seq=2))
        assert store.resolve("esc-1", decision="take_over", approver="a").status is (
            ApprovalStatus.TAKEN_OVER
        )
        assert store.resolve("esc-2", decision="timed_out", approver="system").status is (
            ApprovalStatus.TIMED_OUT
        )

    def test_list_filters(self, store):
        store.create(_ticket("apr-1", run_id="r-1"))
        store.create(_ticket("apr-2", run_id="r-2"))
        store.create(_ticket("esc-3", run_id="r-1", kind="escalation", escalation_seq=1))
        assert {t.id for t in store.list()} == {"apr-1", "apr-2", "esc-3"}
        assert [t.id for t in store.list(run_id="r-1")] == ["apr-1", "esc-3"]
        assert [t.id for t in store.list(kind="escalation")] == ["esc-3"]
        store.resolve("apr-2", decision="approve", approver="a")
        assert [t.id for t in store.list(status=ApprovalStatus.PENDING)] == ["apr-1", "esc-3"]
        assert [t.id for t in store.list_pending(run_id="r-2")] == []


class TestSweepTimeouts:
    def test_sweeps_expired_pending_tickets(self, store):
        old = (datetime.now(UTC) - timedelta(hours=2)).isoformat()
        store.create(_ticket("apr-old", requested_at=old))
        store.create(_ticket("apr-new", requested_at=None))
        swept = sweep_timeouts(store, timeout_minutes=30)
        assert [t.id for t in swept] == ["apr-old"]
        assert store.get("apr-old").status is ApprovalStatus.TIMED_OUT
        assert store.get("apr-new").status is ApprovalStatus.PENDING
        assert store.get("apr-old").approver == "system"

    def test_sweep_uses_injected_clock(self, store):
        # No waiting: two fixed clocks straddle the 30-minute deadline.
        store.create(_ticket("apr-1", requested_at="2026-12-09T11:45:00Z"))
        before_deadline = datetime(2026, 12, 9, 12, 0, 0, tzinfo=UTC)  # cutoff 11:30
        after_deadline = datetime(2026, 12, 9, 12, 30, 0, tzinfo=UTC)  # cutoff 12:00
        assert sweep_timeouts(store, timeout_minutes=30, now=lambda: before_deadline) == []
        assert store.get("apr-1").status is ApprovalStatus.PENDING
        swept = sweep_timeouts(store, timeout_minutes=30, now=lambda: after_deadline)
        assert [t.id for t in swept] == ["apr-1"]

    def test_sweep_calls_resolver_with_thread_payload(self, store):
        old = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
        store.create(_ticket("esc-1", kind="escalation", escalation_seq=1, requested_at=old))
        calls: list[tuple[str, dict]] = []
        sweep_timeouts(
            store,
            timeout_minutes=30,
            resolver=lambda run_id, payload: calls.append((run_id, payload)),
        )
        assert calls == [
            ("r-1", {"decision": "timed_out", "approver": "system",
                     "note": "auto-resolved by timeout sweep after 30 minutes"})
        ]

    def test_sweep_survives_failing_resolver(self, store):
        old = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
        store.create(_ticket("apr-1", requested_at=old))

        def broken_resolver(run_id, payload):
            raise RuntimeError("thread gone")

        swept = sweep_timeouts(store, timeout_minutes=30, resolver=broken_resolver)
        # The fail-safe record survives even when the resume blows up.
        assert len(swept) == 1
        assert store.get("apr-1").status is ApprovalStatus.TIMED_OUT


class TestEscalationHistory:
    def test_history_lists_prior_escalations(self, store):
        store.create(_ticket("e1", kind="escalation", escalation_seq=1,
                             requested_at="2026-12-09T10:00:00Z"))
        store.create(_ticket("e2", kind="escalation", escalation_seq=2,
                             requested_at="2026-12-09T10:05:00Z"))
        store.resolve("e1", decision="reply", approver="jack", note="", info="use ORD-9001")
        history = escalation_history(store, "r-1", before_seq=2)
        assert len(history) == 1
        assert history[0]["escalation_seq"] == 1
        assert history[0]["status"] == "replied"
        assert history[0]["info_summary"] == "use ORD-9001"
        # Without a cutoff, both appear (ordered).
        assert [h["escalation_seq"] for h in escalation_history(store, "r-1")] == [1, 2]
