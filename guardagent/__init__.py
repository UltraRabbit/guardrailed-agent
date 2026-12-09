"""Guardrailed Agent — a sample production-grade AI agent.

Core stance (see README and docs/adr/): the LLM is an *untrusted proposer*;
every tool call passes a deterministic guardrail pipeline (allowlist ->
schema -> parameter-level business rules -> approval gate) that is fully
decoupled from the model.
"""

__version__ = "0.1.0"
