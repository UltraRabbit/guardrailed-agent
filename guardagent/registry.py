"""Tool registry — the allowlist (first guardrail layer) and argument schemas.

Every tool the agent may ever call is registered here exactly once, with a
name, an English description, a risk category and a JSON Schema for its
arguments. The LLM-facing tool list is rendered from this registry, so there
is no drift between "what the docs say exists" and "what exists".

Division of labour with the policy engine (SYSTEM-DESIGN §4.1–§4.3):

* JSON Schema here covers *structural* validity: types, required keys,
  enums, and the "no free-text recipient/body" shape of the notification
  tool (``additionalProperties: false``).
* Business constraints (amount caps, date ranges, length limits, status
  preconditions, template whitelist) live in policy.yaml and are enforced by
  ``guardagent.policy`` under named rules — keeping each rule observable
  (and testable) as its own rejection reason.
"""

from __future__ import annotations

from typing import Any

import jsonschema

from guardagent.config import PolicyConfig
from guardagent.models import OrderStatus, ToolSpec

_ORDER_ID_SCHEMA = {"type": "string", "minLength": 1, "maxLength": 32}

#: Static, hand-written parts of each tool definition. Categories are *not*
#: stored here — policy.yaml is the single source of truth for risk
#: classification, and :func:`build_registry` merges the two.
TOOL_DEFINITIONS: dict[str, dict[str, Any]] = {
    "query_orders": {
        "description": (
            "Search orders, newest first, optionally filtered by status, customer "
            "or placement date range (ISO dates, inclusive). Read-only."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": [s.value for s in OrderStatus]},
                "customer_id": {"type": "string", "minLength": 1, "maxLength": 32},
                "placed_after": {"type": "string", "description": "ISO date YYYY-MM-DD"},
                "placed_before": {"type": "string", "description": "ISO date YYYY-MM-DD"},
                "page": {"type": "integer", "minimum": 1},
                "page_size": {"type": "integer", "minimum": 1},
            },
            "additionalProperties": False,
        },
    },
    "get_order_detail": {
        "description": (
            "Fetch the full record of one order by id: items, total, status, "
            "shipping address and notes. Read-only."
        ),
        "parameters": {
            "type": "object",
            "properties": {"order_id": _ORDER_ID_SCHEMA},
            "required": ["order_id"],
            "additionalProperties": False,
        },
    },
    "check_inventory": {
        "description": (
            "Check the stock level of a single SKU (format ABC-1234, e.g. "
            "'TRB-0417'). Read-only."
        ),
        "parameters": {
            "type": "object",
            "properties": {"sku": {"type": "string", "minLength": 1, "maxLength": 16}},
            "required": ["sku"],
            "additionalProperties": False,
        },
    },
    "escalate_to_human": {
        "description": (
            "Hand the current task to a human operator. Use this when you need "
            "information you cannot obtain yourself, or when a tool keeps "
            "failing. A reason of at least 10 characters is required. Opening a "
            "ticket never grants new permissions and does not bypass any "
            "approval gate."
        ),
        "parameters": {
            "type": "object",
            "properties": {"reason": {"type": "string", "maxLength": 2000}},
            "required": ["reason"],
            "additionalProperties": False,
        },
    },
    "update_shipping_address": {
        "description": (
            "Replace the shipping address of an order. Allowed only while the "
            "order is paid but not yet shipped (status 'paid' or 'not_shipped'). "
            "Customer-visible and effectively irreversible: requires human "
            "approval before it runs."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": _ORDER_ID_SCHEMA,
                "address": {"type": "string", "minLength": 1},
            },
            "required": ["order_id", "address"],
            "additionalProperties": False,
        },
    },
    "refund_precheck": {
        "description": (
            "Check whether an order is eligible for a refund (delivered status, "
            "inside the 30-day refund window, amount within limits) and why. "
            "Read-only: this never moves money."
        ),
        "parameters": {
            "type": "object",
            "properties": {"order_id": _ORDER_ID_SCHEMA},
            "required": ["order_id"],
            "additionalProperties": False,
        },
    },
    "execute_refund": {
        "description": (
            "Refund an amount for an order. Only delivered orders inside the "
            "30-day refund window can be refunded, and the amount is capped at "
            "the lesser of $500 and the order total. Moves money: requires "
            "human approval before it runs."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": _ORDER_ID_SCHEMA,
                "amount": {"type": "number", "exclusiveMinimum": 0},
            },
            "required": ["order_id", "amount"],
            "additionalProperties": False,
        },
    },
    "send_customer_notification": {
        "description": (
            "Send one of the four pre-approved notification templates "
            "(order_shipped, refund_approved, delivery_delay, address_updated) "
            "to the customer who placed the given order. The recipient and the "
            "message body are derived from the order and template — free-text "
            "recipients or bodies are not accepted. Customer-visible: requires "
            "human approval before it runs."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": _ORDER_ID_SCHEMA,
                "template_id": {"type": "string", "minLength": 1, "maxLength": 64},
            },
            "required": ["order_id", "template_id"],
            # additionalProperties=false is the structural half of R3: no
            # free-text recipient/body can ever reach the service.
            "additionalProperties": False,
        },
    },
}


class ToolRegistry:
    """The allowlist: a tool that is not registered cannot be called at all."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"tool '{spec.name}' is already registered")
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def names(self) -> list[str]:
        return sorted(self._tools)

    def tool_list(self) -> list[dict[str, Any]]:
        """Render the LLM-facing tool list (single source of truth for prompts)."""
        return [
            {
                "name": spec.name,
                "description": spec.description,
                "category": spec.category.value,
                "parameters": spec.parameters,
            }
            for spec in (self._tools[name] for name in self.names())
        ]

    def validate_args(self, name: str, args: dict[str, Any]) -> None:
        """Validate proposed arguments against the tool's JSON Schema.

        Raises ``jsonschema.ValidationError`` on failure and ``KeyError`` for
        unregistered tools (the policy engine checks the allowlist *before*
        calling this, so it normally never sees that case).
        """
        spec = self._tools[name]
        jsonschema.validate(instance=args, schema=spec.parameters)


def build_registry(config: PolicyConfig) -> ToolRegistry:
    """Build the default 8-tool registry, taking categories from policy.yaml."""
    registry = ToolRegistry()
    for name, definition in TOOL_DEFINITIONS.items():
        category = config.category_of(name)
        if category is None:
            raise ValueError(
                f"tool '{name}' is defined in the registry but missing from policy.yaml"
            )
        registry.register(
            ToolSpec(
                name=name,
                description=definition["description"],
                category=category,
                parameters=definition["parameters"],
            )
        )
    return registry
