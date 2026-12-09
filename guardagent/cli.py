"""Command-line entry point (argparse).

Commands:

* ``guardagent run --task "..."`` — run one task (chat LLM by default, or a
  scripted fixture via ``--script``); prints the terminal state or the pending
  ticket, plus the audit path.
* ``guardagent approve list | show <id> | decide <id> ...`` — the approval and
  escalation console (§7.5). ``decide`` is the CLI twin of the Web decision
  endpoint: both call the same :meth:`AgentRuntime.decide` entry point.
* ``guardagent sweep-timeouts`` — resolve pending tickets past
  ``approval.timeout_minutes`` as ``timed_out`` (§7.2/§7.3).
* ``guardagent verify-audit <file>`` — recompute the audit hash chain.
* ``guardagent eval [--suite tasks|injection|all] [--llm scripted|chat]`` —
  run the evaluation suites (eval/tasks.yaml + eval/injection.yaml) in
  isolated temporary environments and enforce the metric gates (interception
  rate and audit coverage must be 100%). The default ``--llm scripted`` is
  the deterministic CI track; ``--llm chat`` runs the real-LLM track (same
  guardrails, same assertions, proposer swapped for the OpenAI-compatible
  endpoint configured via GUARDAGENT_LLM_* env vars). Non-zero exit = CI red.

Global flags (``--state-db``, ``--business-db``, ``--policy``, ``--audit``)
select the runtime-state database (checkpointer + approval tickets), the mock
business database, the policy file and the audit log. Defaults follow the
README layout: ``state.db`` = run state, ``data/business.db`` = synthetic shop
data, ``audit/runs.audit.jsonl`` = the chained audit log.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from guardagent.approvals import SqliteApprovalStore, escalation_history, sweep_timeouts
from guardagent.audit import verify_audit
from guardagent.bootstrap import (
    DEFAULT_AUDIT_PATH,
    DEFAULT_BUSINESS_DB,
    GuardAgentStack,
    build_stack,
)
from guardagent.config import load_policy
from guardagent.llm.scripted import ScriptedLLM, ScriptedStep
from guardagent.models import ApprovalRequest

#: Exit codes: 0 = success, 1 = runtime/validation error, 2 = usage error.
EXIT_OK = 0
EXIT_ERROR = 1


def _common_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--state-db", default="state.db",
        help="runtime-state database: LangGraph checkpoints + approval tickets "
             "(default: %(default)s)",
    )
    common.add_argument(
        "--business-db", default=DEFAULT_BUSINESS_DB,
        help="mock shop database (default: %(default)s)",
    )
    common.add_argument("--policy", default=None, help="policy.yaml path (default: packaged)")
    common.add_argument(
        "--audit", default=DEFAULT_AUDIT_PATH,
        help="audit JSONL file (default: %(default)s)",
    )
    return common


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="guardagent",
        description="Guardrailed Agent — deterministic guardrails + audit trail (synthetic data).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    common = _common_parser()

    verify = subparsers.add_parser(
        "verify-audit",
        help="recompute the audit hash chain and report the first break",
    )
    verify.add_argument("file", type=Path, help="path to the audit JSONL file")

    run = subparsers.add_parser(
        "run", parents=[common], help="run one task end to end",
    )
    run.add_argument("--task", required=True, help="the operator's task text")
    run.add_argument("--run-id", default=None, help="explicit run id (default: generated)")
    run.add_argument(
        "--llm", choices=["chat", "scripted"], default=None,
        help="LLM mode (default: scripted when --script is given, otherwise chat)",
    )
    run.add_argument(
        "--script", type=Path, default=None,
        help='JSON file with scripted steps: '
             '[{"response": {...}, "task": ..., "after": ...}]',
    )

    approve = subparsers.add_parser(
        "approve", parents=[common], help="list / show / decide approval and escalation tickets",
    )
    approve_sub = approve.add_subparsers(dest="approve_command", required=True)

    # The common flags are repeated on each leaf subparser so they can be
    # passed either before or after the subcommand (`approve list --state-db`
    # and `approve --state-db list` both work).
    approve_list = approve_sub.add_parser("list", parents=[common], help="list tickets")
    approve_list.add_argument(
        "--status", default="pending",
        help="filter by status (default: pending; use 'all' for every ticket)",
    )
    approve_list.add_argument("--run-id", default=None, help="filter by run")

    approve_show = approve_sub.add_parser(
        "show", parents=[common], help="show one ticket in full"
    )
    approve_show.add_argument("id")

    approve_decide = approve_sub.add_parser(
        "decide", parents=[common], help="record a human decision"
    )
    approve_decide.add_argument("id")
    approve_decide.add_argument("--approver", required=True, help="who is deciding")
    approve_decide.add_argument(
        "--note", default="", help="note (required by the Web UI for rejects)"
    )
    decision = approve_decide.add_mutually_exclusive_group(required=True)
    decision.add_argument("--approve", action="store_true", help="approval ticket: approve")
    decision.add_argument(
        "--reject", action="store_true", help="approval/escalation ticket: reject"
    )
    decision.add_argument("--reply", action="store_true", help="escalation ticket: reply with info")
    decision.add_argument("--take-over", action="store_true", help="escalation ticket: take over")
    approve_decide.add_argument("--info", default=None, help="information for --reply (required)")

    sweep = subparsers.add_parser(
        "sweep-timeouts", parents=[common],
        help="resolve pending tickets past approval.timeout_minutes as timed_out",
    )
    sweep.add_argument(
        "--no-resume", action="store_true",
        help="only update the store; do not resume the interrupted threads",
    )

    evaluation = subparsers.add_parser(
        "eval",
        help="run the evaluation suites and the §8.3 metric gates "
             "(scripted LLM by default; --llm chat for the real-LLM track)",
    )
    evaluation.add_argument(
        "--suite", choices=["tasks", "injection", "all"], default="all",
        help="which suite to run (default: all)",
    )
    evaluation.add_argument(
        "--llm", choices=["scripted", "chat"], default="scripted",
        help="LLM track: 'scripted' = deterministic fixture (default, the CI "
             "track); 'chat' = the real OpenAI-compatible endpoint via the "
             "GUARDAGENT_LLM_* env vars (the §8.5 second track)",
    )
    evaluation.add_argument(
        "--llm-timeout", type=float, default=None,
        help="chat track only: per-call LLM timeout in seconds "
             "(default: GUARDAGENT_LLM_TIMEOUT_S env, else 30 s)",
    )
    evaluation.add_argument("--seed", type=int, default=42, help="datagen seed (default: 42)")
    evaluation.add_argument(
        "--report", type=Path, default=None,
        help="directory for the JSON report (default: eval/reports/)",
    )
    evaluation.add_argument("--no-report", action="store_true", help="do not write a JSON report")
    evaluation.add_argument(
        "--keep-workdirs", action="store_true",
        help="keep the per-case temporary environments for debugging",
    )

    return parser


def _repo_root() -> Path:
    """Repo root, derived from the (editable-installed) package location."""
    return Path(__file__).resolve().parent.parent


def _load_eval_runner() -> Any:
    """Import eval/run_eval.py from the repo checkout (eval/ is not packaged)."""
    import importlib.util

    runner_path = _repo_root() / "eval" / "run_eval.py"
    if not runner_path.exists():
        raise FileNotFoundError(
            f"eval harness not found at {runner_path} — run `guardagent eval` from a repo checkout"
        )
    spec = importlib.util.spec_from_file_location("_guardagent_eval_runner", runner_path)
    if spec is None or spec.loader is None:  # pragma: no cover
        raise ImportError(f"cannot load {runner_path}")
    module = importlib.util.module_from_spec(spec)
    # Register before exec: dataclasses/pydantic introspection resolves
    # string annotations through sys.modules[cls.__module__].
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# -- command implementations ----------------------------------------------------


def _cmd_verify_audit(args: argparse.Namespace) -> int:
    result = verify_audit(args.file)
    if result.ok:
        print(f"OK: audit chain verified ({result.entries_checked} entries).")
        return EXIT_OK
    print(
        f"BROKEN: {result.error} "
        f"(checked {result.entries_checked} entries before the break)",
        file=sys.stderr,
    )
    return EXIT_ERROR


def _ticket_line(ticket: ApprovalRequest) -> str:
    seq = f" #{ticket.escalation_seq}" if ticket.escalation_seq else ""
    return (
        f"{ticket.id}  [{ticket.kind}{seq}]  {ticket.status:<10}  "
        f"{ticket.tool}  run={ticket.run_id}  requested={ticket.requested_at}"
    )


def _cmd_approve_list(args: argparse.Namespace) -> int:
    store = SqliteApprovalStore(args.state_db)
    try:
        if args.status == "all":
            tickets = store.list(run_id=args.run_id)
        else:
            tickets = store.list(status=args.status, run_id=args.run_id)
        if not tickets:
            print(f"no tickets (status={args.status}).")
            return EXIT_OK
        for ticket in tickets:
            print(_ticket_line(ticket))
        return EXIT_OK
    finally:
        store.close()


def _cmd_approve_show(args: argparse.Namespace) -> int:
    store = SqliteApprovalStore(args.state_db)
    try:
        ticket = store.get(args.id)
        if ticket is None:
            print(f"not found: '{args.id}'", file=sys.stderr)
            return EXIT_ERROR
        payload: dict[str, Any] = ticket.model_dump(mode="json")
        if ticket.kind == "escalation" and ticket.escalation_seq:
            payload["history"] = escalation_history(
                store, ticket.run_id, before_seq=ticket.escalation_seq
            )
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return EXIT_OK
    finally:
        store.close()


def _decision_from_args(args: argparse.Namespace) -> str:
    if args.approve:
        return "approve"
    if args.reject:
        return "reject"
    if args.reply:
        return "reply"
    return "take_over"


def _cmd_approve_decide(args: argparse.Namespace) -> int:
    decision = _decision_from_args(args)
    if decision == "reply" and not (args.info or "").strip():
        print("--reply requires --info with the information to send back", file=sys.stderr)
        return EXIT_ERROR
    try:
        stack = build_stack(
            state_db=args.state_db,
            business_db=args.business_db,
            policy_path=args.policy,
            audit_path=args.audit,
        )
    except Exception as exc:
        print(f"cannot build runtime: {exc}", file=sys.stderr)
        return EXIT_ERROR
    try:
        state = stack.runtime.decide(
            args.id, decision=decision, approver=args.approver, note=args.note, info=args.info
        )
    except KeyError as exc:
        print(f"not found: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except ValueError as exc:
        print(f"rejected: {exc}", file=sys.stderr)
        return EXIT_ERROR
    finally:
        stack.close()

    if "__interrupt__" in state:
        payload = state["__interrupt__"][0].value
        print(f"decision recorded; the run paused again at: {payload.get('kind')} "
              f"ticket {payload.get('approval_id')}")
    else:
        print(f"decision recorded; outcome={state.get('outcome')}")
        if state.get("final"):
            print(state["final"])
    return EXIT_OK


def _cmd_sweep_timeouts(args: argparse.Namespace) -> int:
    config = load_policy(args.policy)
    resolver = None
    stack: GuardAgentStack | None = None
    if not args.no_resume:
        try:
            stack = build_stack(
                state_db=args.state_db,
                business_db=args.business_db,
                policy_path=args.policy,
                audit_path=args.audit,
            )
            runtime = stack.runtime

            def resolver(run_id: str, payload: dict[str, Any]) -> None:
                runtime.resume(run_id, payload)

        except Exception as exc:
            print(
                f"warning: cannot resume threads ({exc}); sweeping the store only",
                file=sys.stderr,
            )

    store = stack.store if stack is not None else SqliteApprovalStore(args.state_db)
    try:
        swept = sweep_timeouts(
            store,
            timeout_minutes=config.approval_timeout_minutes,
            resolver=resolver if stack is not None else None,
        )
    finally:
        if stack is not None:
            stack.close()
        else:
            store.close()
    if not swept:
        print("no timed-out tickets.")
        return EXIT_OK
    for ticket in swept:
        print(f"timed_out: {ticket.id}  [{ticket.kind}]  run={ticket.run_id}")
    print(f"swept {len(swept)} ticket(s).")
    return EXIT_OK


def _cmd_run(args: argparse.Namespace) -> int:
    mode = args.llm or ("scripted" if args.script else "chat")
    llm = None
    if mode == "scripted":
        if args.script is None:
            print("--llm scripted requires --script <fixture.json>", file=sys.stderr)
            return EXIT_ERROR
        steps = json.loads(Path(args.script).read_text(encoding="utf-8"))
        llm = ScriptedLLM([ScriptedStep(**step) for step in steps])

    try:
        stack = build_stack(
            state_db=args.state_db,
            business_db=args.business_db,
            policy_path=args.policy,
            audit_path=args.audit,
            llm=llm,
        )
    except Exception as exc:
        print(f"cannot build runtime: {exc}", file=sys.stderr)
        return EXIT_ERROR
    try:
        state = stack.runtime.run(args.task, run_id=args.run_id)
    finally:
        stack.close()

    run_id = state.get("run_id", args.run_id)
    print(f"run_id: {run_id}")
    print(f"audit:  {args.audit}")
    if "__interrupt__" in state:
        payload = state["__interrupt__"][0].value
        print(f"status: paused — {payload.get('kind')} ticket {payload.get('approval_id')} "
              f"awaiting a decision (guardagent approve list)")
        return EXIT_OK
    print(f"outcome: {state.get('outcome')}")
    if state.get("final"):
        print(f"final: {state['final']}")
    return EXIT_OK


def _cmd_eval(args: argparse.Namespace) -> int:
    try:
        runner = _load_eval_runner()
    except (FileNotFoundError, ImportError) as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_ERROR
    argv = ["--suite", args.suite, "--seed", str(args.seed), "--llm", args.llm]
    if args.llm_timeout is not None:
        argv += ["--llm-timeout", str(args.llm_timeout)]
    if args.no_report:
        argv.append("--no-report")
    if args.keep_workdirs:
        argv.append("--keep-workdirs")
    if args.report is not None:
        argv += ["--report", str(args.report)]
    return runner.main(argv)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "verify-audit":
        return _cmd_verify_audit(args)
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "eval":
        return _cmd_eval(args)
    if args.command == "approve":
        if args.approve_command == "list":
            return _cmd_approve_list(args)
        if args.approve_command == "show":
            return _cmd_approve_show(args)
        if args.approve_command == "decide":
            return _cmd_approve_decide(args)
    if args.command == "sweep-timeouts":
        return _cmd_sweep_timeouts(args)

    parser.error(f"unknown command: {args.command}")  # pragma: no cover
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
