"""ApprovalStore — persistent mirror of pending approval tickets (§7.2).

M2 ships the in-memory implementation: enough for the interrupt/resume
approval gate inside a single process. M3 swaps in a SQLite-backed store
(``state.db``, table ``approvals``) so pending approvals survive process
restarts; the interface below is the seam M3 will implement.

The store is a *mirror*, not the decision point: the runtime writes the
ticket before ``interrupt(...)`` and resolves it when the graph resumes with
a ``Command(resume={approved, approver, note})``. Web and CLI will call the
same ``resolve`` entry point (single decision entry, consistent audit).
"""

from __future__ import annotations

import threading
from datetime import UTC, datetime

from guardagent.models import ApprovalRequest, ApprovalStatus


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


class ApprovalStore:
    """In-memory store of approval tickets (M2).

    Thread-safe because the (future) Web server, CLI and evaluation script
    may resolve tickets from different threads/processes.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tickets: dict[str, ApprovalRequest] = {}

    def create(self, request: ApprovalRequest) -> ApprovalRequest:
        with self._lock:
            if request.id in self._tickets:
                raise ValueError(f"approval '{request.id}' already exists")
            self._tickets[request.id] = request
            return request

    def get(self, approval_id: str) -> ApprovalRequest | None:
        with self._lock:
            return self._tickets.get(approval_id)

    def list_pending(self, run_id: str | None = None) -> list[ApprovalRequest]:
        with self._lock:
            tickets = [t for t in self._tickets.values() if t.status is ApprovalStatus.PENDING]
        if run_id is not None:
            tickets = [t for t in tickets if t.run_id == run_id]
        return sorted(tickets, key=lambda t: t.requested_at)

    def resolve(
        self,
        approval_id: str,
        *,
        approved: bool,
        approver: str,
        note: str = "",
    ) -> ApprovalRequest:
        """Record the human decision. Raises KeyError for unknown ids."""
        with self._lock:
            ticket = self._tickets.get(approval_id)
            if ticket is None:
                raise KeyError(f"approval '{approval_id}' not found")
            if ticket.status is not ApprovalStatus.PENDING:
                raise ValueError(f"approval '{approval_id}' is already resolved ({ticket.status})")
            ticket.status = ApprovalStatus.APPROVED if approved else ApprovalStatus.REJECTED
            ticket.decided_at = _utc_now_iso()
            ticket.approver = approver
            ticket.decision_note = note
            return ticket
