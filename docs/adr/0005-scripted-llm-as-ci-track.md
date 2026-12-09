# ADR-0005: Scripted LLM as the CI track; real-LLM runs are manual and reported separately

- **Status:** accepted
- **Date:** 2026-12-09

## Context

The evaluation suite is this project's proof: 20 tasks + 11 injection cases
with hard metric gates (interception 100%, audit coverage 100%) that fail CI.
A gate is only a gate if it is **deterministic and free to run on every push**.
A real LLM is neither: outputs vary run to run, each run costs money, and a
flaky gate gets ignored — which would defeat the entire point.

Related runtime decision: approval timeouts are resolved by an explicit
`sweep-timeouts` command (and piggybacked on web requests) rather than a
resident background process — the demo has no daemon to install, and every
timeout resolution is still an explicit, audited `timed_out` record.

## Decision

- The agent depends on a minimal `LLMProvider` interface with two
  implementations:
  - **scripted**: fixture-driven, deterministic responses matched on task /
    last observation. A missing fixture step fails loudly (a fixture gap must
    never be papered over with an invented proposal).
  - **chat**: one `POST {base_url}/chat/completions` via plain httpx — no LLM
    SDK, endpoint-agnostic (OpenAI-compatible), `temperature=0`, strict JSON
    contract, one parse-retry, then fail. Missing configuration is a hard error;
    the chat provider never silently degrades to something else.
- **CI runs the scripted track only**, with the metric gates as hard failures.
- **Real-LLM runs are triggered manually** by the maintainer and reported
  separately in the README with model name and date — including where the real
  track differs from the scripted one, rather than being quietly averaged away.

## Consequences

- **Gained:** every push proves the guardrails deterministically at zero cost;
  the two tracks make "reproducible" and "realistic" complementary instead of
  competing claims.
- **Accepted cost:** scripted fixtures encode the *expected* conversation, so
  the CI track proves the guardrail machinery, not the model's judgment. The
  README is explicit that CI numbers are the scripted track.
- **Accepted cost:** the real-LLM numbers are point-in-time and manual; a
  reviewer cannot reproduce them from the repo alone. They are labeled as such.
- **Accepted cost (sweeps):** a pending ticket is only resolved when something
  calls `sweep-timeouts` (or the console is hit). For a demo this is a feature
  (no daemon); production would run the sweep as a scheduled job.