"""Command-line entry point (argparse, SYSTEM-DESIGN §9.1).

M2 implements the ``verify-audit`` subcommand only; ``run`` / ``approve`` /
``eval`` / ``sweep-timeouts`` arrive with M3/M4 and will hang off the same
parser skeleton.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from guardagent.audit import verify_audit


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="guardagent",
        description="Guardrailed Agent — deterministic guardrails + audit trail (synthetic data).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    verify = subparsers.add_parser(
        "verify-audit",
        help="recompute the audit hash chain and report the first break",
    )
    verify.add_argument("file", type=Path, help="path to the audit JSONL file")

    # M3/M4 placeholders are intentionally not registered yet: an unimplemented
    # command should fail loudly ("invalid choice"), not pretend to work.
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "verify-audit":
        result = verify_audit(args.file)
        if result.ok:
            print(f"OK: audit chain verified ({result.entries_checked} entries).")
            return 0
        print(
            f"BROKEN: {result.error} "
            f"(checked {result.entries_checked} entries before the break)",
            file=sys.stderr,
        )
        return 1

    parser.error(f"unknown command: {args.command}")  # pragma: no cover
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
