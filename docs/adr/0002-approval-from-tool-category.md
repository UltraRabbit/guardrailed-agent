# ADR-0002: Approval requirements are derived solely from the tool category

- **Status:** accepted
- **Date:** 2026-12-09

## Context

Every tool has exactly one risk `category` in `policy.yaml`:

| category | meaning | handling |
| --- | --- | --- |
| `read` | read-only query | auto-pass |
| `reversible_write` | reversible, non-business-surface write (only `escalate_to_human` here) | auto-pass + audit + escalation flow |
| `irreversible` | externally visible / money / irreversible state change | **must be explicitly approved**; timeout = reject |
| *(not listed)* | anything outside the allowlist | rejected outright |

The category encodes **blast radius on the business world** — money, customer
contact, irreversible state — not "does it write to a database". (That is why
`escalate_to_human`, which does write, is `reversible_write`: opening a ticket
is reversible and is the safe exit.)

The tempting alternative is a per-tool `requires_approval: true/false` flag
alongside the category.

## Decision

**Approval requirements are derived from the category and nothing else.** The
config loader refuses a `requires_approval` field, and self-checks at load time
(e.g. `execute_refund` must be `irreversible` with a `max_amount`;
`send_customer_notification` must declare a non-empty template whitelist).

## Consequences

- **Gained:** no configuration drift. There is no way for a tool to be
  classified "irreversible" while quietly escaping the gate, because no second
  knob exists. The three-tier semantics stay honest: category = blast radius.
- **Accepted cost:** slightly less expressive config — you cannot, for example,
  exempt one specific `read` tool from a future read-audit requirement without
  introducing a new category.
- **Why that is fine:** expressiveness in the risk model is exactly the kind of
  flexibility that gets misused under deadline pressure. A narrower config
  language is a guardrail on the guardrails.