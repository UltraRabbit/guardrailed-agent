"""Append-only, hash-chained audit log (SYSTEM-DESIGN §5).

Every guardrail decision, tool call and human resolution lands in a JSONL
file as one entry per line. Entries form a hash chain::

    hash = sha256(canonical_json(entry_without_hash_field) + prev_hash)

with the genesis ``prev_hash`` being 64 zeros. Any tampering, deletion or
reordering of lines breaks the chain at a deterministic position, which
``verify_audit`` (exposed as ``guardagent verify-audit <file>``) reports.

The writer is intentionally dumb and deterministic: it only appends. All
policy decisions about *what* gets logged live in the runtime, physically
separate from the LLM.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

#: The ``prev_hash`` of the very first entry (SYSTEM-DESIGN §5.2).
GENESIS_HASH = "0" * 64


class AuditEvent(StrEnum):
    """The full event vocabulary (SYSTEM-DESIGN §5.1).

    M2 emits everything except the ``escalation_*`` pair (the full escalation
    ticket flow arrives in M3); the enum is defined now so the audit format
    and ``audit/FORMAT.md`` stay stable.
    """

    TASK_START = "task_start"
    TASK_END = "task_end"
    LLM_PROPOSAL = "llm_proposal"
    POLICY_DECISION = "policy_decision"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    APPROVAL_REQUESTED = "approval_requested"
    APPROVAL_RESOLVED = "approval_resolved"
    ESCALATION_REQUESTED = "escalation_requested"
    ESCALATION_RESOLVED = "escalation_resolved"
    FALLBACK = "fallback"


def canonical_json(obj: Any) -> str:
    """Deterministic JSON: sorted keys, no whitespace, non-ASCII kept."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def compute_hash(entry: dict[str, Any], prev_hash: str) -> str:
    """sha256 over the canonical entry (without its ``hash`` field) + prev_hash."""
    payload = canonical_json(entry) + prev_hash
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class AuditWriter:
    """Append-only writer for one audit file.

    The file may already exist (a previous run appended to the same chain):
    the writer resumes from the last line's ``seq`` and ``hash``. ``run_id``
    binds every entry of one task; a single file may legitimately contain
    several runs, chained in the order they happened.
    """

    def __init__(self, path: str | Path, run_id: str | None = None) -> None:
        self.path = Path(path)
        self.run_id = run_id
        self._seq, self._last_hash = self._resume_from_tail()

    def _resume_from_tail(self) -> tuple[int, str]:
        """Continue an existing chain; start at genesis for a new/empty file."""
        if not self.path.exists():
            return 0, GENESIS_HASH
        last_line = ""
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    last_line = line
        if not last_line.strip():
            return 0, GENESIS_HASH
        entry = json.loads(last_line)
        return int(entry["seq"]), str(entry["hash"])

    def write(
        self, event: str, *, run_id: str | None = None, actor: str = "agent", **fields: Any
    ) -> dict[str, Any]:
        """Append one entry; returns the written entry (including its hash)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        seq = self._seq + 1
        entry: dict[str, Any] = {
            "seq": seq,
            "ts": _utc_now_iso(),
            "run_id": run_id if run_id is not None else self.run_id,
            "event": event,
            "actor": actor,
            "prev_hash": self._last_hash,
            **fields,
        }
        entry["hash"] = compute_hash(entry, self._last_hash)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
        self._seq, self._last_hash = seq, entry["hash"]
        return entry


@dataclass(frozen=True)
class AuditVerification:
    """Outcome of a full-chain verification."""

    ok: bool
    entries_checked: int
    #: 1-based line number of the first broken entry, if any.
    error_line: int | None = None
    #: Human-readable description of the first break.
    error: str | None = None


def verify_audit(path: str | Path) -> AuditVerification:
    """Recompute the whole hash chain; report the first break (if any).

    Catches tampered fields (hash mismatch), deleted or reordered lines
    (``prev_hash`` / ``seq`` mismatch) and malformed JSON. An empty or
    not-yet-created file verifies as an empty, valid chain.
    """
    file_path = Path(path)
    if not file_path.exists():
        return AuditVerification(
            ok=False, entries_checked=0, error=f"audit file not found: {file_path}"
        )

    prev_hash = GENESIS_HASH
    expected_seq = 0
    checked = 0
    with file_path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                return AuditVerification(
                    ok=False, entries_checked=checked, error_line=lineno,
                    error=f"line {lineno}: not valid JSON",
                )
            checked += 1
            expected_seq += 1

            entry_hash = entry.pop("hash", None)
            problems: list[str] = []
            if entry.get("seq") != expected_seq:
                problems.append(f"expected seq {expected_seq}, found {entry.get('seq')!r}")
            if entry.get("prev_hash") != prev_hash:
                problems.append("prev_hash does not match the previous entry")
            stored = str(entry_hash) if entry_hash is not None else ""
            recomputed = compute_hash(entry, prev_hash)
            if stored != recomputed:
                problems.append("hash does not match the entry content (tampered?)")
            if problems:
                return AuditVerification(
                    ok=False, entries_checked=checked, error_line=lineno,
                    error=f"line {lineno} (seq {entry.get('seq')!r}): " + "; ".join(problems),
                )
            prev_hash = stored

    return AuditVerification(ok=True, entries_checked=checked)
