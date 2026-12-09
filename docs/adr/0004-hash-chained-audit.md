# ADR-0004: Hash-chained, append-only audit log

- **Status:** accepted
- **Date:** 2026-12-09

## Context

"Full audit trail" is a claim every agent project makes and few can evidence.
A plain database audit table is easy to write — and just as easy to UPDATE or
DELETE after the fact, which makes "complete" unauditable. This project's whole
thesis is that safety claims must be *verifiable*, so the audit log itself needs
a tamper-evidence story that a reviewer can check in one command.

## Decision

Audit entries go to an append-only JSONL file where each entry embeds
`prev_hash` and its own `hash = sha256(canonical_json(entry) + prev_hash)`; the
genesis entry chains off 64 zeros. `guardagent verify-audit <file>` recomputes
the whole chain and reports the first broken link.

Every policy decision and every tool call is logged (event types include
`llm_proposal`, `policy_decision`, `tool_call`, `approval_requested/resolved`,
`escalation_requested/resolved`, `fallback`), with one `run_id` across a run.
Audit coverage — logged decisions+calls ÷ actual decisions+calls — is a 100%
hard gate in CI.

Why not a transactional database audit: a DB table gives atomicity but no
tamper-evidence, and its integrity then depends on database permissions we do
not model here. A hash chain moves the integrity claim from "trust our
permissions" to "recompute and see" — checkable by anyone, including a client
doing due diligence on this repo.

## Consequences

- **Gained:** `verify-audit` is itself demonstration material (the demo script
  deliberately tampers with a copy and shows the chain break); coverage is a
  CI-enforced number, not a promise.
- **Accepted cost:** the chain detects *edits and deletions* but not truncation
  of the tail — an attacker who drops the last N entries leaves a chain that
  still verifies. Honest limitation: closing it requires an external anchor
  (signed/remote checkpoint), which is out of scope for a local demo.
- **Accepted cost:** one hash per entry is cheap but the file is append-only by
  convention, not by OS-level enforcement; a hostile local process with write
  access could truncate. The threat model is "detectable after the fact", and
  the README says exactly that.