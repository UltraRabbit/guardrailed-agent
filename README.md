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