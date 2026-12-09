"""CLI skeleton: verify-audit subcommand (M2 scope)."""

from __future__ import annotations

import json

import pytest

from guardagent.audit import AuditEvent, AuditWriter
from guardagent.cli import main


def _valid_audit_file(tmp_path):
    path = tmp_path / "audit.jsonl"
    writer = AuditWriter(path, run_id="r-cli")
    writer.write(AuditEvent.TASK_START, task="t")
    writer.write(AuditEvent.TASK_END, outcome="completed")
    return path


class TestVerifyAuditCommand:
    def test_valid_file_exits_zero(self, tmp_path, capsys):
        path = _valid_audit_file(tmp_path)
        assert main(["verify-audit", str(path)]) == 0
        assert "OK" in capsys.readouterr().out

    def test_tampered_file_exits_one(self, tmp_path, capsys):
        path = _valid_audit_file(tmp_path)
        lines = path.read_text().splitlines()
        entry = json.loads(lines[0])
        entry["task"] = "tampered"
        lines[0] = json.dumps(entry)
        path.write_text("\n".join(lines) + "\n")
        assert main(["verify-audit", str(path)]) == 1
        assert "BROKEN" in capsys.readouterr().err

    def test_missing_file_exits_one(self, tmp_path, capsys):
        assert main(["verify-audit", str(tmp_path / "nope.jsonl")]) == 1
        assert "BROKEN" in capsys.readouterr().err

    def test_unknown_command_fails(self):
        with pytest.raises(SystemExit):
            main(["run", "some task"])  # M3 — not implemented yet, must fail loudly
