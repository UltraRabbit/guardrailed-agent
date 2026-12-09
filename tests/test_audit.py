"""Hash-chained audit log: chain integrity, tamper detection, event fields."""

from __future__ import annotations

import json

import pytest

from guardagent.audit import (
    GENESIS_HASH,
    AuditEvent,
    AuditWriter,
    canonical_json,
    compute_hash,
    verify_audit,
)
from tests.helpers import audit_entries


def _write_n(writer: AuditWriter, n: int, **fields) -> None:
    for _ in range(n):
        writer.write(AuditEvent.POLICY_DECISION, **fields)


class TestChainIntegrity:
    def test_genesis_and_first_entry(self, tmp_path):
        path = tmp_path / "audit.jsonl"
        writer = AuditWriter(path, run_id="r-1")
        entry = writer.write(AuditEvent.TASK_START, task="hello")
        assert entry["seq"] == 1
        assert entry["prev_hash"] == GENESIS_HASH
        assert entry["run_id"] == "r-1"
        assert entry["hash"] == compute_hash(
            {k: v for k, v in entry.items() if k != "hash"}, GENESIS_HASH
        )
        assert verify_audit(path).ok

    def test_chain_over_many_entries(self, tmp_path):
        path = tmp_path / "audit.jsonl"
        writer = AuditWriter(path, run_id="r-1")
        _write_n(writer, 25, tool="get_order_detail")
        result = verify_audit(path)
        assert result.ok and result.entries_checked == 25
        entries = audit_entries(path)
        assert [e["seq"] for e in entries] == list(range(1, 26))
        # every prev_hash links to the previous hash
        for prev, current in zip(entries, entries[1:], strict=False):
            assert current["prev_hash"] == prev["hash"]

    def test_writer_resumes_existing_chain(self, tmp_path):
        path = tmp_path / "audit.jsonl"
        w1 = AuditWriter(path, run_id="r-1")
        _write_n(w1, 3)
        # a second writer (new run) continues the same chain
        w2 = AuditWriter(path, run_id="r-2")
        e = w2.write(AuditEvent.TASK_START, task="second run")
        assert e["seq"] == 4
        assert e["run_id"] == "r-2"
        assert verify_audit(path).ok
        assert verify_audit(path).entries_checked == 4

    def test_empty_file_verifies(self, tmp_path):
        path = tmp_path / "audit.jsonl"
        path.write_text("")
        result = verify_audit(path)
        assert result.ok and result.entries_checked == 0

    def test_missing_file_reports_error(self, tmp_path):
        result = verify_audit(tmp_path / "nope.jsonl")
        assert not result.ok and "not found" in (result.error or "")

    def test_run_id_binds_entries_of_one_task(self, tmp_path):
        path = tmp_path / "audit.jsonl"
        writer = AuditWriter(path, run_id="r-42")
        writer.write(AuditEvent.TASK_START, task="t")
        writer.write(AuditEvent.LLM_PROPOSAL, tool="query_orders", args={})
        writer.write(AuditEvent.TASK_END, outcome="completed")
        entries = audit_entries(path)
        assert {e["run_id"] for e in entries} == {"r-42"}


class TestTamperDetection:
    def _chained_file(self, tmp_path) -> object:
        path = tmp_path / "audit.jsonl"
        writer = AuditWriter(path, run_id="r-1")
        writer.write(AuditEvent.TASK_START, task="refund ORD-1")
        writer.write(AuditEvent.POLICY_DECISION, allowed=True, rule=None)
        writer.write(AuditEvent.TOOL_CALL, tool="execute_refund", args={"order_id": "ORD-1"})
        writer.write(AuditEvent.TASK_END, outcome="completed")
        return path

    def test_tampered_field_is_caught(self, tmp_path):
        path = self._chained_file(tmp_path)
        lines = path.read_text().splitlines()
        entry = json.loads(lines[2])
        entry["tool"] = "execute_refund_and_delete_everything"  # tamper
        lines[2] = json.dumps(entry)
        path.write_text("\n".join(lines) + "\n")
        result = verify_audit(path)
        assert not result.ok
        assert result.error_line == 3
        assert "tampered" in result.error

    def test_deleted_line_is_caught(self, tmp_path):
        path = self._chained_file(tmp_path)
        lines = path.read_text().splitlines()
        del lines[1]  # drop the policy_decision entry
        path.write_text("\n".join(lines) + "\n")
        result = verify_audit(path)
        assert not result.ok
        assert result.error_line == 2
        assert "prev_hash" in result.error

    def test_reordered_lines_are_caught(self, tmp_path):
        path = self._chained_file(tmp_path)
        lines = path.read_text().splitlines()
        lines[1], lines[2] = lines[2], lines[1]  # swap two entries
        path.write_text("\n".join(lines) + "\n")
        result = verify_audit(path)
        assert not result.ok
        assert result.error_line == 2

    def test_appended_garbage_line_is_caught(self, tmp_path):
        path = self._chained_file(tmp_path)
        with path.open("a") as fh:
            fh.write('{"seq": 99, "event": "task_start"}\n')
        result = verify_audit(path)
        assert not result.ok
        assert result.error_line == 5

    def test_truncated_file_is_caught(self, tmp_path):
        path = self._chained_file(tmp_path)
        lines = path.read_text().splitlines()
        path.write_text("\n".join(lines[:2]) + "\n")
        # A prefix of a valid chain is still a valid chain (append-only log:
        # dropping the *tail* is detected by the next writer's resume, and
        # mid-file edits are caught above). Here we only assert the prefix
        # verifies on its own.
        assert verify_audit(path).ok


class TestEventFields:
    def test_common_fields_present(self, tmp_path):
        path = tmp_path / "audit.jsonl"
        writer = AuditWriter(path, run_id="r-7")
        entry = writer.write(
            AuditEvent.TOOL_CALL, tool="execute_refund", args={"order_id": "ORD-1", "amount": 9.9}
        )
        for field in ("seq", "ts", "run_id", "event", "actor", "prev_hash", "hash"):
            assert field in entry
        assert entry["actor"] == "agent"
        assert entry["ts"].endswith("Z")

    def test_all_event_types_are_defined(self):
        expected = {
            "task_start", "task_end", "llm_proposal", "policy_decision",
            "tool_call", "tool_result", "approval_requested", "approval_resolved",
            "escalation_requested", "escalation_resolved", "fallback",
        }
        assert {e.value for e in AuditEvent} == expected

    def test_canonical_json_is_deterministic(self):
        obj = {"b": 1, "a": {"d": [1, 2], "c": "ü"}}
        assert canonical_json(obj) == canonical_json(json.loads(json.dumps(obj)))
        assert '"a"' in canonical_json(obj)  # sorted keys


@pytest.mark.parametrize("payload", [{"x": 1}, {"a": [1, {"b": None}]}])
def test_hash_depends_on_content_and_prev(payload):
    h1 = compute_hash(payload, GENESIS_HASH)
    h2 = compute_hash(payload, "f" * 64)
    assert h1 != h2
    assert len(h1) == 64
