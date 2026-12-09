# ADR-0001: LangGraph over a hand-rolled loop

- **Status:** accepted
- **Date:** 2026-12-09

## Context

The core interaction of this project is a *durable* human-in-the-loop gate: an
irreversible action pauses, a human may decide hours later, and the paused run
must survive a process restart. Recent framework comparison surveys consistently
identify durable approvals — pause, persist, resume after restart — as the
dividing line between agent frameworks, and LangGraph is repeatedly rated the
strongest option for exactly that pattern (`interrupt` + checkpointer + resume
from persisted graph state). It is also the most-deployed dedicated agent
framework by download volume, and "LangGraph & Python" appears verbatim in real
job posts for this kind of system.

The alternatives were considered:

- **A hand-rolled loop** (~20 lines for the happy path): but then the
  checkpointer, the interrupt/resume protocol and restart recovery are all
  ours to build, test and maintain — reinventing the part that is *not* the
  point of this project.
- **Other agent frameworks**: several handle approvals only in-process (a
  paused run dies with the process), or are built around a single vendor's
  ecosystem.

## Decision

Use **LangGraph** for the agent state machine, with a SQLite checkpointer
(`thread_id = run_id`) and `interrupt`/`Command(resume=...)` for the approval
and escalation gates.

Crucially, the guardrails are **not** in the framework: the policy pipeline,
ticket store and audit writer are plain deterministic modules that live outside
the graph nodes' framework-specific wiring. The framework is plumbing; the
discipline is ours.

## Consequences

- **Gained:** durable HITL for free (pause → restart → resume is a tested
  integration path, `tests/test_restart_recovery.py`); a widely recognized
  vocabulary for clients evaluating the repo.
- **Accepted cost:** LangGraph's graph/checkpoint concepts add a learning curve,
  and some clients hold opinions about the LangChain ecosystem.
- **Mitigation for that cost:** the guardrail pipeline is physically separated
  from the framework, so it can be reused if the loop engine is ever swapped.
  If you disagree with the framework choice, the safety argument of this repo
  still stands on its own modules.