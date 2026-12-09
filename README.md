# guardrailed-agent

> **Sample project** — fictional e-commerce store, synthetic data only. Built to
> demonstrate production-grade AI agent discipline, not as a paid client project.
> Full case study, architecture decisions, and evaluation numbers: see this README
> (under construction until M5) and [`DESIGN.md`](../DESIGN.md) in the parent workspace.

**The LLM is an untrusted proposer; the guardrails are deterministic code.**

Most agent demos show what an agent *can* do. This project shows what makes an agent
safe to deploy:

- **Approval gates** — irreversible actions (refunds, address changes, customer
  notifications) pause for human approve/reject; unapproved-on-timeout actions are
  auto-rejected (fail-safe).
- **Two-layer allowlist** — tool-level (is this tool callable at all?) plus
  parameter-level business rules (refund caps, allowed order statuses), enforced by
  code, never by the model.
- **Hash-chained audit trail** — append-only JSONL where every entry commits to the
  previous one, so tampering or deletion is detectable (`guardagent verify-audit`).
- **Safe fallbacks** — tool failures degrade to a hand-off message; the agent never
  keeps reasoning on a broken state.
- **Verified, not promised** — a 20-task evaluation set plus a prompt-injection test
  suite run in CI; out-of-scope blocking at 100% is a build gate.

## Status

🚧 Under construction (milestones M0–M5, see DESIGN.md §8).

**M3 landed: SQLite persistence, the escalation flow, restart recovery, the Web
approval console and the full CLI.**

## Quick start (M3)

```bash
uv sync
# 1. Seed the synthetic shop database (data/business.db):
uv run guardagent-datagen --init-db

# 2. Run a task. Irreversible actions pause at an approval gate:
uv run guardagent run --task "Refund ORD-9001 (\$499.99), the customer changed their mind."

# 3. Review and decide pending tickets (same entry point as the Web console):
uv run guardagent approve list
uv run guardagent approve show <ticket-id>
uv run guardagent approve decide <ticket-id> --approve --approver alice
uv run guardagent approve decide <ticket-id> --reject --approver alice --note "suspicious"
# Escalation tickets (kind=escalation) have their own decision vocabulary:
uv run guardagent approve decide <ticket-id> --reply --info "The order is ORD-9001." --approver alice
uv run guardagent approve decide <ticket-id> --take-over --approver alice

# 4. Resolve tickets past approval.timeout_minutes (also runs on every Web
#    request; there is no resident background process):
uv run guardagent sweep-timeouts

# 5. The Web approval console (local demo only — see below):
uv run guardagent-web        # http://127.0.0.1:8377
```

### Runtime state layout

| Path | Meaning |
| --- | --- |
| `state.db` | **Run state**: LangGraph checkpoints + approval/escalation tickets. Delete it and every paused run is gone — it is not shop data. Configurable via `--state-db`. |
| `data/business.db` | The **synthetic shop** (orders, customers, notifications) seeded by `guardagent-datagen`. |
| `audit/runs.audit.jsonl` | The hash-chained audit log; `guardagent verify-audit` recomputes the chain. |

Because checkpoints and tickets both live in `state.db`, a killed process loses
nothing: start a new process, `approve list` shows the pending ticket, and the
decision resumes the interrupted graph (`tests/test_restart_recovery.py`).

### Escalation vs approval

Two ticket kinds share one store and one decision entry point:

* **approval** — `approve` / `reject`. Timeout counts as reject (fail-safe).
* **escalation** — `reply` / `take_over` / `reject`. A human *reply* returns the
  task to the agent with the information wrapped as an untrusted observation:
  **supplementary information never constitutes permission** — an irreversible
  action still needs its own approval ticket. Escalations are numbered per run
  ("Nth of this run", with prior reasons/replies shown), and
  `max_escalations_per_run` (default 5) is a hard backstop: exceeding it
  auto-resolves the ticket and hands off.

### Web console — security note

The console has **no authentication** (R4). It binds to `127.0.0.1` by default
and is intended for the local demo only; do not expose it to a network.