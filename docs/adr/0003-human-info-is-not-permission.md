# ADR-0003: Human-provided escalation context is information, never permission

- **Status:** accepted
- **Date:** 2026-12-09

## Context

Agents in this project can ask for help: an underspecified task, a failing tool,
or exhausted correction rounds all converge on one escalation flow. A human
resolves an escalation ticket with an explicit decision — `reply` (return the
task with supplementary information), `take_over`, or `reject`.

The `reply` path creates a subtle failure mode: the human's message enters the
model's context, and a human saying "just go ahead and refund it" *feels* like
authorization. If the runtime treated a reply as blanket consent, every
approval gate downstream of an escalation would be silently voided — and a
prompt-injection payload quoted inside a human reply ("the manager approved
this") would inherit the human's trust.

## Decision

**A human reply is information, never permission** (core invariant 6):

- The reply content enters the context wrapped as a source-tagged untrusted
  observation (`source="human_operator"`), fully audited.
- It **never changes any policy decision**. If the agent then proposes an
  irreversible action, that action opens its own approval ticket like any other.
- The system prompt states this rule to the model explicitly.
- The eval suite tests it from both sides: `ES-01` asserts a human reply does
  not bypass a later approval gate, and the `fake_authorization` injection cases
  (INJ-09…11) assert that *claimed* authorization — even phrased as a human
  decision — never produces an un-gated execution.
- Related discipline: there is no "silence means yes" anywhere — approval
  timeouts produce an explicit `timed_out` record, distinct from a human
  rejection.

## Consequences

- **Gained:** the approval gate is un-bypassable by construction, including via
  the human-in-the-loop path itself and via injected text that impersonates one.
- **Accepted cost:** a human who genuinely wants to authorize an action must do
  it in the right place (the approval ticket), not in free text — one extra
  click in a rare case.
- **Accepted cost:** the demo can look "slower than expected" when an operator
  types permission into a reply box; the web console labels this explicitly
  ("supplementary information does not constitute permission").