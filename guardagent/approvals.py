"""ApprovalStore — persistent mirror of approval/escalation tickets (§7.2).

Two implementations share one interface:

* :class:`ApprovalStore` — in-memory (kept for tests and single-process use);
* :class:`SqliteApprovalStore` — SQLite file (``state.db``, table
  ``approvals``), so pending tickets survive process restarts (§7.4).

The store is a *mirror*, not the decision point: the runtime writes the
ticket before ``interrupt(...)`` and records the resolution when the graph
resumes with ``Command(resume={decision, approver, note, info})``. Web and
CLI both resolve through the single :meth:`~guardagent.runtime.AgentRuntime.decide`
entry point (consistent audit); :func:`sweep_timeouts` is the system-side
timeout path (§7.2/§7.3).

Decision vocabulary (SYSTEM-DESIGN §7.1):

* ``kind=approval``:   approve | reject          (system: timed_out)
* ``kind=escalation``: reply | take_over | reject (system: timed_out | backstop)
"""

from __future__ import annotations

import json
import sqlite3
import sys
import threading
from collections.abc import Callable, Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from guardagent.models import (
    ApprovalRequest,
    ApprovalStatus,
    valid_decisions_for,
)

#: Default location of the runtime-state database (checkpointer + approvals).
#: Deliberately separate from ``data/business.db``: state.db is run state,
#: business.db is the (regenerable) synthetic shop data (SYSTEM-DESIGN §3.3).
DEFAULT_STATE_DB = "state.db"


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def parse_utc(value: str) -> datetime:
    """Parse an ISO-8601 timestamp, treating naive values as UTC."""
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


_STATUS_BY_DECISION: dict[str, ApprovalStatus] = {
    "approve": ApprovalStatus.APPROVED,
    "reject": ApprovalStatus.REJECTED,
    "reply": ApprovalStatus.REPLIED,
    "take_over": ApprovalStatus.TAKEN_OVER,
    "timed_out": ApprovalStatus.TIMED_OUT,
    "backstop": ApprovalStatus.TIMED_OUT,  # system auto-termination, recorded distinctly
}


def _legacy_decision(decision: str | None, approved: bool | None) -> str:
    """Accept the M2 boolean ``approved=`` spelling alongside ``decision=``."""
    if decision is not None:
        return decision
    if approved is not None:
        return "approve" if approved else "reject"
    raise ValueError("resolve() requires decision= (or the legacy approved=)")


def status_for_decision(kind: str, decision: str) -> ApprovalStatus:
    """Map a decision string onto the ticket status, validating the kind."""
    if decision not in valid_decisions_for(kind):
        raise ValueError(
            f"decision '{decision}' is not valid for a '{kind}' ticket "
            f"(allowed: {', '.join(sorted(valid_decisions_for(kind)))})"
        )
    return _STATUS_BY_DECISION[decision]


class _TicketStore:
    """Shared behavior for the two stores (interface contract, §7.2)."""

    def create(self, request: ApprovalRequest) -> ApprovalRequest:
        raise NotImplementedError

    def get(self, approval_id: str) -> ApprovalRequest | None:
        raise NotImplementedError

    def list(
        self,
        *,
        run_id: str | None = None,
        kind: str | None = None,
        status: ApprovalStatus | str | None = None,
    ) -> list[ApprovalRequest]:
        raise NotImplementedError

    def list_pending(self, run_id: str | None = None) -> list[ApprovalRequest]:
        raise NotImplementedError

    def resolve(
        self,
        approval_id: str,
        *,
        decision: str | None = None,
        approver: str,
        note: str = "",
        info: str | None = None,
        decided_at: str | None = None,
        approved: bool | None = None,
    ) -> ApprovalRequest:
        raise NotImplementedError


class ApprovalStore(_TicketStore):
    """In-memory store of tickets (single-process; kept for tests)."""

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

    def list(
        self,
        *,
        run_id: str | None = None,
        kind: str | None = None,
        status: ApprovalStatus | str | None = None,
    ) -> list[ApprovalRequest]:
        with self._lock:
            tickets = list(self._tickets.values())
        if run_id is not None:
            tickets = [t for t in tickets if t.run_id == run_id]
        if kind is not None:
            tickets = [t for t in tickets if t.kind == kind]
        if status is not None:
            tickets = [t for t in tickets if str(t.status) == str(status)]
        return sorted(tickets, key=lambda t: t.requested_at)

    def list_pending(self, run_id: str | None = None) -> list[ApprovalRequest]:
        return self.list(run_id=run_id, status=ApprovalStatus.PENDING)

    def resolve(
        self,
        approval_id: str,
        *,
        decision: str | None = None,
        approver: str,
        note: str = "",
        info: str | None = None,
        decided_at: str | None = None,
        approved: bool | None = None,
    ) -> ApprovalRequest:
        """Record a decision. Raises KeyError for unknown ids.

        ``approved`` is the M2 boolean spelling, kept for compatibility:
        ``approved=True/False`` maps to ``decision="approve"/"reject"``.
        """
        decision = _legacy_decision(decision, approved)
        with self._lock:
            ticket = self._tickets.get(approval_id)
            if ticket is None:
                raise KeyError(f"approval '{approval_id}' not found")
            if ticket.status is not ApprovalStatus.PENDING:
                raise ValueError(f"approval '{approval_id}' is already resolved ({ticket.status})")
            ticket.status = status_for_decision(ticket.kind, decision)
            ticket.decided_at = decided_at or _utc_now_iso()
            ticket.approver = approver
            ticket.decision_note = note
            if info is not None:
                ticket.info = info
            return ticket


class SqliteApprovalStore(_TicketStore):
    """SQLite-backed ticket store (``state.db``, table ``approvals``).

    Single-process semantics: one connection guarded by a lock (the Web
    server, CLI and evaluation script each run in their own process; SQLite
    file locking serializes writers). ``path`` may be ``":memory:"``.
    """

    _SCHEMA = """
    CREATE TABLE IF NOT EXISTS approvals (
        id             TEXT PRIMARY KEY,
        run_id         TEXT NOT NULL,
        thread_id      TEXT NOT NULL DEFAULT '',
        kind           TEXT NOT NULL DEFAULT 'approval',
        tool           TEXT NOT NULL,
        args_json      TEXT NOT NULL DEFAULT '{}',
        reasoning      TEXT NOT NULL DEFAULT '',
        status         TEXT NOT NULL DEFAULT 'pending',
        requested_at   TEXT NOT NULL,
        decided_at     TEXT,
        approver       TEXT,
        note           TEXT NOT NULL DEFAULT '',
        info           TEXT NOT NULL DEFAULT '',
        escalation_seq INTEGER
    );
    CREATE INDEX IF NOT EXISTS idx_approvals_status ON approvals (status);
    CREATE INDEX IF NOT EXISTS idx_approvals_run ON approvals (run_id, kind);
    """

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(self._SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # -- row mapping ----------------------------------------------------------

    @staticmethod
    def _row_to_ticket(row: sqlite3.Row) -> ApprovalRequest:
        return ApprovalRequest(
            id=row["id"],
            run_id=row["run_id"],
            thread_id=row["thread_id"] or row["run_id"],
            kind=row["kind"],
            tool=row["tool"],
            args=json.loads(row["args_json"]),
            reasoning=row["reasoning"],
            status=ApprovalStatus(row["status"]),
            requested_at=row["requested_at"],
            decided_at=row["decided_at"],
            approver=row["approver"],
            decision_note=row["note"],
            info=row["info"],
            escalation_seq=row["escalation_seq"],
        )

    # -- interface ---------------------------------------------------------------

    def create(self, request: ApprovalRequest) -> ApprovalRequest:
        with self._lock:
            try:
                self._conn.execute(
                    "INSERT INTO approvals (id, run_id, thread_id, kind, tool, args_json,"
                    " reasoning, status, requested_at, decided_at, approver, note, info,"
                    " escalation_seq) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        request.id,
                        request.run_id,
                        request.thread_id or request.run_id,
                        request.kind,
                        request.tool,
                        json.dumps(request.args, default=str),
                        request.reasoning,
                        str(request.status),
                        request.requested_at,
                        request.decided_at,
                        request.approver,
                        request.decision_note,
                        request.info,
                        request.escalation_seq,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"approval '{request.id}' already exists") from exc
            self._conn.commit()
            return request

    def get(self, approval_id: str) -> ApprovalRequest | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM approvals WHERE id = ?", (approval_id,)
            ).fetchone()
        return self._row_to_ticket(row) if row else None

    def list(
        self,
        *,
        run_id: str | None = None,
        kind: str | None = None,
        status: ApprovalStatus | str | None = None,
    ) -> list[ApprovalRequest]:
        query = "SELECT * FROM approvals"
        clauses: list[str] = []
        params: list[Any] = []
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        if kind is not None:
            clauses.append("kind = ?")
            params.append(kind)
        if status is not None:
            clauses.append("status = ?")
            params.append(str(status))
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY requested_at, id"
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [self._row_to_ticket(row) for row in rows]

    def list_pending(self, run_id: str | None = None) -> list[ApprovalRequest]:
        return self.list(run_id=run_id, status=ApprovalStatus.PENDING)

    def resolve(
        self,
        approval_id: str,
        *,
        decision: str | None = None,
        approver: str,
        note: str = "",
        info: str | None = None,
        decided_at: str | None = None,
        approved: bool | None = None,
    ) -> ApprovalRequest:
        """Record a decision (validated against the ticket kind).

        Raises ``KeyError`` for unknown ids and ``ValueError`` for an invalid
        decision or an already-resolved ticket.
        """
        decision = _legacy_decision(decision, approved)
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM approvals WHERE id = ?", (approval_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"approval '{approval_id}' not found")
            ticket = self._row_to_ticket(row)
            if ticket.status is not ApprovalStatus.PENDING:
                raise ValueError(f"approval '{approval_id}' is already resolved ({ticket.status})")
            new_status = status_for_decision(ticket.kind, decision)
            self._conn.execute(
                "UPDATE approvals SET status = ?, decided_at = ?, approver = ?, note = ?,"
                " info = COALESCE(?, info) WHERE id = ?",
                (
                    str(new_status),
                    decided_at or _utc_now_iso(),
                    approver,
                    note,
                    info,
                    approval_id,
                ),
            )
            self._conn.commit()
            ticket.status = new_status
            ticket.decided_at = decided_at or ticket.decided_at
            ticket.approver = approver
            ticket.decision_note = note
            if info is not None:
                ticket.info = info
            return ticket


def sweep_timeouts(
    store: _TicketStore,
    *,
    timeout_minutes: float,
    now: Callable[[], datetime] | None = None,
    resolver: Callable[[str, dict[str, Any]], Any] | None = None,
) -> list[ApprovalRequest]:
    """Resolve every pending ticket older than ``timeout_minutes`` (§7.2/§7.3).

    * ``kind=approval``  -> ``timed_out`` (= rejection; the action never runs)
    * ``kind=escalation`` -> ``timed_out`` (= handed_off; fail-safe, no hang)

    ``now`` is injectable for tests (second-scale timeouts without waiting).
    ``resolver`` — when given — is called as ``resolver(run_id, resume_payload)``
    for each swept ticket so a live runtime can continue (and terminate) the
    interrupted thread; the demo mode has no resident sweeper, so this is
    triggered from the Web polling loop and ``guardagent sweep-timeouts``.

    Returns the tickets that were resolved by this sweep.
    """
    clock = now or (lambda: datetime.now(UTC))
    cutoff = clock() - timedelta(minutes=float(timeout_minutes))
    swept: list[ApprovalRequest] = []
    for ticket in store.list_pending():
        try:
            requested_at = parse_utc(ticket.requested_at)
        except ValueError:
            continue  # unparseable timestamp: leave it alone rather than guess
        if requested_at > cutoff:
            continue
        note = f"auto-resolved by timeout sweep after {timeout_minutes} minutes"
        store.resolve(ticket.id, decision="timed_out", approver="system", note=note)
        swept.append(ticket)
        if resolver is not None:
            # The ticket is already safely resolved (fail-safe recorded); a
            # failed thread resume must not undo or hide the sweep result.
            try:
                resolver(
                    ticket.thread_id or ticket.run_id,
                    {"decision": "timed_out", "approver": "system", "note": note},
                )
            except Exception as exc:  # pragma: no cover - defensive
                print(
                    f"warning: timed-out ticket '{ticket.id}' resolved, but resuming "
                    f"thread '{ticket.run_id}' failed: {exc}",
                    file=sys.stderr,
                )
    return swept


def escalation_history(
    store: _TicketStore, run_id: str, *, before_seq: int | None = None
) -> list[dict[str, Any]]:
    """Prior escalation tickets of a run — the "Nth escalation" context (§7.6).

    Each entry summarizes one earlier escalation (sequence number, reason,
    how it ended, and the human's reply summary) so the operator sees when an
    agent keeps asking for the same kind of information.
    """
    items: Iterable[ApprovalRequest] = store.list(run_id=run_id, kind="escalation")
    history = []
    for ticket in items:
        if ticket.escalation_seq is None:
            continue
        if before_seq is not None and ticket.escalation_seq >= before_seq:
            continue
        history.append(
            {
                "escalation_seq": ticket.escalation_seq,
                "reason": str(ticket.args.get("reason", "")),
                "status": str(ticket.status),
                "decision": ticket.decision_note or str(ticket.status),
                "info_summary": _truncate(ticket.info or ticket.decision_note, 160),
            }
        )
    return sorted(history, key=lambda item: item["escalation_seq"])


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."
