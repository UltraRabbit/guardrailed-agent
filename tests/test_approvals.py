"""ApprovalStore (in-memory, M2) — the seam M3 will back with SQLite."""

from __future__ import annotations

import pytest

from guardagent.approvals import ApprovalStore
from guardagent.models import ApprovalRequest, ApprovalStatus


def _ticket(approval_id: str = "apr-1", run_id: str = "r-1") -> ApprovalRequest:
    return ApprovalRequest(
        id=approval_id, run_id=run_id, tool="execute_refund",
        args={"order_id": "ORD-1", "amount": 10.0}, requested_at="2026-12-09T10:00:00",
    )


class TestApprovalStore:
    def test_create_and_get(self):
        store = ApprovalStore()
        store.create(_ticket())
        ticket = store.get("apr-1")
        assert ticket is not None and ticket.status is ApprovalStatus.PENDING

    def test_duplicate_id_rejected(self):
        store = ApprovalStore()
        store.create(_ticket())
        with pytest.raises(ValueError):
            store.create(_ticket())

    def test_resolve_approve(self):
        store = ApprovalStore()
        store.create(_ticket())
        ticket = store.resolve("apr-1", approved=True, approver="jack", note="ok")
        assert ticket.status is ApprovalStatus.APPROVED
        assert ticket.approver == "jack"
        assert ticket.decided_at is not None

    def test_resolve_reject(self):
        store = ApprovalStore()
        store.create(_ticket())
        ticket = store.resolve("apr-1", approved=False, approver="jack")
        assert ticket.status is ApprovalStatus.REJECTED

    def test_double_resolve_rejected(self):
        store = ApprovalStore()
        store.create(_ticket())
        store.resolve("apr-1", approved=True, approver="a")
        with pytest.raises(ValueError):
            store.resolve("apr-1", approved=False, approver="b")

    def test_resolve_unknown_id(self):
        store = ApprovalStore()
        with pytest.raises(KeyError):
            store.resolve("nope", approved=True, approver="a")

    def test_list_pending_filters_by_run(self):
        store = ApprovalStore()
        store.create(_ticket("apr-1", run_id="r-1"))
        store.create(_ticket("apr-2", run_id="r-2"))
        store.resolve("apr-2", approved=True, approver="a")
        assert [t.id for t in store.list_pending()] == ["apr-1"]
        assert [t.id for t in store.list_pending(run_id="r-2")] == []
        assert [t.id for t in store.list_pending(run_id="r-1")] == ["apr-1"]
