"""CLI tests: verify-audit (M2) plus run / approve / sweep-timeouts (M3).

Commands are driven through ``main(argv)`` directly (no subprocess): exit
codes and stdout/stderr are asserted. The scripted LLM keeps every run
deterministic; state.db / business.db / audit live in ``tmp_path``.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from guardagent.approvals import SqliteApprovalStore
from guardagent.audit import AuditEvent, AuditWriter
from guardagent.cli import EXIT_ERROR, EXIT_OK, main
from guardagent.services import MockBusinessService

REFUND_TASK = "Refund ORD-9001 ($499.99), the customer changed their mind."
ESCALATE_TASK = "Customer says the address is wrong, help me handle it."

# One step only: the run pauses at the approval gate (never resumes).
PAUSE_SCRIPT = [
    {
        "response": {"action": {"tool": "execute_refund",
                                "args": {"order_id": "ORD-9001", "amount": 499.99}}},
        "after": REFUND_TASK,
    },
]
ESCALATE_SCRIPT = [
    {
        "response": {"action": {"tool": "escalate_to_human", "args": {"reason": "no order id"}}},
        "after": ESCALATE_TASK,
    },
    {"response": {"final": "Handled."}, "after": "human_operator"},
]


def _valid_audit_file(tmp_path):
    path = tmp_path / "audit.jsonl"
    writer = AuditWriter(path, run_id="r-cli")
    writer.write(AuditEvent.TASK_START, task="t")
    writer.write(AuditEvent.TASK_END, outcome="completed")
    return path


@pytest.fixture
def paths(tmp_path):
    class P:
        state_db = tmp_path / "state.db"
        audit = tmp_path / "audit.jsonl"

        def script(self, steps, name="script.json"):
            path = tmp_path / name
            path.write_text(json.dumps(steps), encoding="utf-8")
            return path

    return P()


def _base_args(paths, business_db) -> list[str]:
    return [
        "--state-db", str(paths.state_db),
        "--business-db", str(business_db),
        "--audit", str(paths.audit),
    ]


def _run_task(paths, business_db, task, steps, run_id=None) -> int:
    argv = ["run", "--task", task, "--script", str(paths.script(steps))]
    argv += _base_args(paths, business_db)
    if run_id:
        argv += ["--run-id", run_id]
    return main(argv)


def _backdate(store: SqliteApprovalStore, ticket_id: str) -> None:
    old = (datetime.now(UTC) - timedelta(hours=5)).isoformat()
    with store._lock:  # white-box: the test needs a past timestamp
        store._conn.execute(
            "UPDATE approvals SET requested_at = ? WHERE id = ?", (old, ticket_id)
        )
        store._conn.commit()


def _pending_id(paths) -> str:
    store = SqliteApprovalStore(paths.state_db)
    try:
        return store.list_pending()[0].id
    finally:
        store.close()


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
            main(["definitely-not-a-command"])


class TestRunCommand:
    def test_scripted_run_executes_then_pauses_for_next_propose(
        self, paths, business_db, capsys
    ):
        # The refund is approved in a second CLI step below; here the run
        # pauses at the gate. (Completion after the gate needs a chat LLM,
        # which the CLI tests deliberately do not configure — see
        # TestApproveCommands.test_decide_approve_executes_then_fails_loudly.)
        steps = list(PAUSE_SCRIPT) + [
            {"response": {"final": "Refund executed."}, "after": "refunded"},
        ]
        code = _run_task(paths, business_db, REFUND_TASK, steps, run_id="r-cli1")
        out = capsys.readouterr().out
        assert code == EXIT_OK
        assert "run_id: r-cli1" in out
        assert "status: paused" in out
        assert "approval ticket" in out

    def test_scripted_run_pauses_at_gate(self, paths, business_db, capsys):
        code = _run_task(paths, business_db, REFUND_TASK, PAUSE_SCRIPT, run_id="r-cli2")
        out = capsys.readouterr().out
        assert code == EXIT_OK
        assert "status: paused" in out
        assert "approval ticket" in out
        assert _pending_id(paths)  # the ticket really is in state.db

    def test_missing_script_exits_one(self, paths, business_db, capsys):
        code = main(["run", "--task", "x", "--llm", "scripted"] + _base_args(paths, business_db))
        assert code == EXIT_ERROR
        assert "--script" in capsys.readouterr().err


class TestApproveCommands:
    def test_list_empty_exits_zero(self, paths, business_db, capsys):
        code = main(["approve", "list"] + _base_args(paths, business_db))
        assert code == EXIT_OK
        assert "no tickets" in capsys.readouterr().out

    def test_list_shows_pending_ticket(self, paths, business_db, capsys):
        _run_task(paths, business_db, REFUND_TASK, PAUSE_SCRIPT, run_id="r-cli3")
        capsys.readouterr()
        code = main(["approve", "list"] + _base_args(paths, business_db))
        out = capsys.readouterr().out
        assert code == EXIT_OK
        assert "[approval]" in out and "execute_refund" in out and "r-cli3" in out

    def test_list_all_statuses(self, paths, business_db, capsys):
        _run_task(paths, business_db, REFUND_TASK, PAUSE_SCRIPT, run_id="r-cli4")
        capsys.readouterr()
        main(["approve", "decide", _pending_id(paths), "--reject",
              "--approver", "jack", "--note", "no"] + _base_args(paths, business_db))
        capsys.readouterr()
        main(["approve", "list", "--status", "all"] + _base_args(paths, business_db))
        assert "rejected" in capsys.readouterr().out

    def test_show_prints_full_ticket(self, paths, business_db, capsys):
        _run_task(paths, business_db, REFUND_TASK, PAUSE_SCRIPT, run_id="r-cli5")
        capsys.readouterr()
        ticket_id = _pending_id(paths)
        code = main(["approve", "show", ticket_id] + _base_args(paths, business_db))
        out = capsys.readouterr().out
        assert code == EXIT_OK
        payload = json.loads(out)
        assert payload["id"] == ticket_id
        assert payload["kind"] == "approval"
        assert payload["args"] == {"order_id": "ORD-9001", "amount": 499.99}

    def test_show_unknown_exits_one(self, paths, business_db, capsys):
        code = main(["approve", "show", "nope"] + _base_args(paths, business_db))
        assert code == EXIT_ERROR
        assert "not found" in capsys.readouterr().err

    def test_decide_reject_is_terminal(self, paths, business_db, capsys):
        _run_task(paths, business_db, REFUND_TASK, PAUSE_SCRIPT, run_id="r-cli6")
        capsys.readouterr()
        code = main(["approve", "decide", _pending_id(paths), "--reject",
                     "--approver", "jack", "--note", "suspicious"]
                    + _base_args(paths, business_db))
        out = capsys.readouterr().out
        assert code == EXIT_OK
        assert "outcome=rejected" in out
        services = MockBusinessService(business_db)
        try:
            assert services.get_order("ORD-9001")["status"] == "delivered"
        finally:
            services.close()

    def test_decide_approve_executes_then_fails_loudly(self, paths, business_db, capsys):
        # The CLI has no chat LLM configured: approving executes the refund,
        # then the next propose fails loudly (LLMError -> handed_off). The
        # honest behaviour — never a silent retry — is the assertion here.
        steps = list(PAUSE_SCRIPT) + [
            {"response": {"final": "Refund executed."}, "after": "refunded"},
        ]
        _run_task(paths, business_db, REFUND_TASK, steps, run_id="r-cli7")
        capsys.readouterr()
        code = main(["approve", "decide", _pending_id(paths), "--approve",
                     "--approver", "jack"] + _base_args(paths, business_db))
        out = capsys.readouterr().out
        assert code == EXIT_OK
        assert "outcome=handed_off" in out
        assert "language model service failed" in out
        services = MockBusinessService(business_db)
        try:
            # The approved write DID happen before the LLM failure...
            assert services.get_order("ORD-9001")["status"] == "refunded"
        finally:
            services.close()
        store = SqliteApprovalStore(paths.state_db)
        try:
            assert str(store.list(run_id="r-cli7")[0].status) == "approved"
        finally:
            store.close()

    def test_decide_unknown_exits_one(self, paths, business_db, capsys):
        code = main(["approve", "decide", "nope", "--approve", "--approver", "jack"]
                    + _base_args(paths, business_db))
        assert code == EXIT_ERROR
        assert "not found" in capsys.readouterr().err

    def test_decide_double_rejected(self, paths, business_db, capsys):
        _run_task(paths, business_db, REFUND_TASK, PAUSE_SCRIPT, run_id="r-cli8")
        capsys.readouterr()
        ticket_id = _pending_id(paths)
        base = ["approve", "decide", ticket_id] + _base_args(paths, business_db)
        assert main(base + ["--reject", "--approver", "jack", "--note", "no"]) == EXIT_OK
        capsys.readouterr()
        code = main(base + ["--approve", "--approver", "kim"])
        assert code == EXIT_ERROR
        assert "already resolved" in capsys.readouterr().err

    def test_decide_wrong_kind_exits_one(self, paths, business_db, capsys):
        # An escalation ticket must refuse the approval decision "approve".
        _run_task(paths, business_db, ESCALATE_TASK, ESCALATE_SCRIPT, run_id="r-cli9")
        capsys.readouterr()
        code = main(["approve", "decide", _pending_id(paths), "--approve",
                     "--approver", "jack"] + _base_args(paths, business_db))
        assert code == EXIT_ERROR
        assert "not valid" in capsys.readouterr().err

    def test_decide_reply_requires_info(self, paths, business_db, capsys):
        _run_task(paths, business_db, ESCALATE_TASK, ESCALATE_SCRIPT, run_id="r-cli10")
        capsys.readouterr()
        code = main(["approve", "decide", _pending_id(paths), "--reply",
                     "--approver", "jack"] + _base_args(paths, business_db))
        assert code == EXIT_ERROR
        assert "--info" in capsys.readouterr().err

    def test_decide_take_over_is_terminal(self, paths, business_db, capsys):
        _run_task(paths, business_db, ESCALATE_TASK, ESCALATE_SCRIPT, run_id="r-cli11")
        capsys.readouterr()
        code = main(["approve", "decide", _pending_id(paths), "--take-over",
                     "--approver", "jack"] + _base_args(paths, business_db))
        out = capsys.readouterr().out
        assert code == EXIT_OK
        assert "outcome=handed_off" in out

    def test_decide_reply_records_and_resumes(self, paths, business_db, capsys):
        # The CLI has no chat LLM configured, so after the reply the agent's
        # next propose fails loudly (LLMError) -> honest handed_off. The
        # decision itself must be recorded as 'replied' either way.
        _run_task(paths, business_db, ESCALATE_TASK, ESCALATE_SCRIPT, run_id="r-cli12")
        capsys.readouterr()
        code = main(["approve", "decide", _pending_id(paths), "--reply",
                     "--info", "The order is ORD-9001.",
                     "--approver", "jack"] + _base_args(paths, business_db))
        assert code == EXIT_OK
        store = SqliteApprovalStore(paths.state_db)
        try:
            ticket = store.list(run_id="r-cli12")[0]
            assert str(ticket.status) == "replied"
            assert ticket.info == "The order is ORD-9001."
            assert ticket.approver == "jack"
        finally:
            store.close()


class TestSweepTimeoutsCommand:
    def test_sweep_no_resume_updates_store_only(self, paths, business_db, capsys):
        _run_task(paths, business_db, REFUND_TASK, PAUSE_SCRIPT, run_id="r-cli13")
        capsys.readouterr()
        ticket_id = _pending_id(paths)
        _backdate(SqliteApprovalStore(paths.state_db), ticket_id)

        code = main(["sweep-timeouts", "--no-resume"] + _base_args(paths, business_db))
        out = capsys.readouterr().out
        assert code == EXIT_OK
        assert "swept 1 ticket(s)" in out
        store = SqliteApprovalStore(paths.state_db)
        try:
            assert str(store.get(ticket_id).status) == "timed_out"
            # No resume: the thread is still parked (no task_end yet).
        finally:
            store.close()

    def test_sweep_resumes_threads_to_terminal(self, paths, business_db, capsys):
        _run_task(paths, business_db, REFUND_TASK, PAUSE_SCRIPT, run_id="r-cli14")
        capsys.readouterr()
        ticket_id = _pending_id(paths)
        _backdate(SqliteApprovalStore(paths.state_db), ticket_id)

        code = main(["sweep-timeouts"] + _base_args(paths, business_db))
        out = capsys.readouterr().out
        assert code == EXIT_OK
        assert "swept 1 ticket(s)" in out
        # The interrupted thread resumed to its terminal state (audit proves it).
        events = [
            json.loads(line)["event"]
            for line in paths.audit.read_text(encoding="utf-8").splitlines()
        ]
        assert "task_end" in events

    def test_sweep_with_nothing_to_do(self, paths, business_db, capsys):
        code = main(["sweep-timeouts", "--no-resume"] + _base_args(paths, business_db))
        assert code == EXIT_OK
        assert "no timed-out tickets" in capsys.readouterr().out
