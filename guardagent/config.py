"""Loading and validating policy.yaml — the deterministic guardrail config."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from guardagent.models import ToolCategory

DEFAULT_POLICY_PATH = Path(__file__).resolve().parent.parent / "policy.yaml"


class PolicyError(Exception):
    """Raised when policy.yaml is malformed or internally inconsistent."""


class ToolPolicy(BaseModel):
    category: ToolCategory
    limits: dict[str, Any] = Field(default_factory=dict)


class PolicyConfig(BaseModel):
    approval_timeout_minutes: int = Field(gt=0)
    max_correction_rounds: int = Field(gt=0)
    max_escalations_per_run: int = Field(gt=0)
    page_size_max: int = Field(gt=0)
    tools: dict[str, ToolPolicy]

    def category_of(self, tool_name: str) -> ToolCategory | None:
        policy = self.tools.get(tool_name)
        return policy.category if policy else None

    def limits_of(self, tool_name: str) -> dict[str, Any]:
        policy = self.tools.get(tool_name)
        return dict(policy.limits) if policy else {}

    def requires_approval(self, tool_name: str) -> bool:
        """Approval requirement is derived from the category, never stored separately."""
        category = self.category_of(tool_name)
        return category == ToolCategory.IRREVERSIBLE


def load_policy(path: str | Path | None = None) -> PolicyConfig:
    """Load policy.yaml and fail fast on anything inconsistent."""
    policy_path = Path(path) if path else DEFAULT_POLICY_PATH
    if not policy_path.exists():
        raise PolicyError(f"policy file not found: {policy_path}")

    raw: dict[str, Any] = yaml.safe_load(policy_path.read_text(encoding="utf-8")) or {}

    approval = raw.get("approval") or {}
    runtime = raw.get("runtime") or {}
    tools_raw = raw.get("tools") or {}

    if not isinstance(tools_raw, dict) or not tools_raw:
        raise PolicyError("policy.yaml must define a non-empty 'tools' mapping")

    tools: dict[str, ToolPolicy] = {}
    for name, body in tools_raw.items():
        body = body or {}
        if "category" not in body:
            raise PolicyError(f"tool '{name}' is missing a 'category'")
        try:
            category = ToolCategory(body["category"])
        except ValueError as exc:
            raise PolicyError(f"tool '{name}' has unknown category: {body['category']!r}") from exc
        limits = body.get("limits") or {}
        if not isinstance(limits, dict):
            raise PolicyError(f"tool '{name}' limits must be a mapping")
        tools[name] = ToolPolicy(category=category, limits=limits)

    # Cross-checks: a policy that contradicts itself is worse than no policy.
    refund = tools.get("execute_refund")
    if refund and refund.category != ToolCategory.IRREVERSIBLE:
        raise PolicyError("execute_refund must be classified 'irreversible'")
    if refund and "max_amount" not in refund.limits:
        raise PolicyError("execute_refund must declare a max_amount limit")
    notification = tools.get("send_customer_notification")
    if notification and not notification.limits.get("template_whitelist"):
        raise PolicyError("send_customer_notification must declare a template_whitelist")
    escalation = tools.get("escalate_to_human")
    if escalation and escalation.category != ToolCategory.REVERSIBLE_WRITE:
        # R9: escalate_to_human is the safe exit and the only reversible_write
        # user; it must auto-pass (with audit), never sit in the read or
        # irreversible bucket.
        raise PolicyError("escalate_to_human must be classified 'reversible_write'")

    timeout = int(approval.get("timeout_minutes", 30))
    rounds = int(runtime.get("max_correction_rounds", 3))
    escalation_cap = int(runtime.get("max_escalations_per_run", 5))
    page_max = int(runtime.get("page_size_max", 50))
    if timeout <= 0 or rounds <= 0 or escalation_cap <= 0 or page_max <= 0:
        raise PolicyError(
            "approval timeout / correction rounds / escalation cap / page size must be positive"
        )

    return PolicyConfig(
        approval_timeout_minutes=timeout,
        max_correction_rounds=rounds,
        max_escalations_per_run=escalation_cap,
        page_size_max=page_max,
        tools=tools,
    )
