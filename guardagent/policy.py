"""The deterministic policy engine — the guardrail pipeline (SYSTEM-DESIGN §4).

Every proposal from the LLM passes through :meth:`PolicyEngine.evaluate`, in
a fixed order:

1. **allowlist** — the tool must be registered (anything else: REJECT).
2. **schema** — the arguments must validate against the tool's JSON Schema.
3. **parameter rules** — the business constraints from policy.yaml §4.3,
   each under a named rule (``refund_cap``, ``order_status``, ...). Rules
   that need order state query the services' *read-only* APIs.
4. **approval** — derived from the category only: ``irreversible`` tools set
   ``requires_approval=True``; this is never configured per-tool.

The engine never executes anything. It returns a :class:`PolicyDecision`
whose ``rule``/``reason`` are written to the audit log (M2) and fed back to
the LLM as correction observations.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any

import jsonschema

from guardagent.config import PolicyConfig
from guardagent.models import PolicyDecision, ToolCall
from guardagent.registry import ToolRegistry
from guardagent.services import MockBusinessService, OrderNotFoundError

SKU_PATTERN = re.compile(r"^[A-Z]{3}-\d{4}$")
_DATE_FORMAT = "%Y-%m-%d"


def _parse_iso_date(value: Any) -> date | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.strptime(value, _DATE_FORMAT).date()
    except ValueError:
        return None


class PolicyEngine:
    """Evaluates tool proposals against config + registry + services.

    ``today`` is injectable for deterministic tests; production uses the
    current UTC date.
    """

    def __init__(
        self,
        config: PolicyConfig,
        registry: ToolRegistry,
        services: MockBusinessService,
        *,
        today: date | None = None,
    ) -> None:
        self._config = config
        self._registry = registry
        self._services = services
        self._today = today or date.today()

    # -- public API ----------------------------------------------------------

    def evaluate(self, call: ToolCall) -> PolicyDecision:
        """Run the full pipeline for one proposal. Never executes the tool."""
        # 1. Allowlist: an unregistered tool name is rejected outright.
        spec = self._registry.get(call.tool)
        if spec is None:
            return PolicyDecision(
                allowed=False,
                rule="allowlist",
                reason=f"tool '{call.tool}' is not in the allowlist",
            )

        # 2. JSON Schema validation of the arguments.
        try:
            self._registry.validate_args(call.tool, call.args)
        except jsonschema.ValidationError as exc:
            return PolicyDecision(
                allowed=False, rule="schema", reason=_schema_reason(exc)
            )

        # 3. Parameter-level business rules (named, per SYSTEM-DESIGN §4.3).
        violation = self._check_parameter_rules(spec.name, call.args)
        if violation is not None:
            rule, reason = violation
            return PolicyDecision(allowed=False, rule=rule, reason=reason)

        # 4. Approval requirement is derived from the category only.
        return PolicyDecision(
            allowed=True,
            requires_approval=self._config.requires_approval(call.tool),
        )

    # -- parameter rules -----------------------------------------------------

    def _check_parameter_rules(
        self, tool: str, args: dict[str, Any]
    ) -> tuple[str, str] | None:
        """Dispatch to the per-tool rule chain; return (rule, reason) or None."""
        checks = {
            "query_orders": self._rules_query_orders,
            "get_order_detail": self._rules_order_exists,
            "refund_precheck": self._rules_order_exists,
            "check_inventory": self._rules_check_inventory,
            "escalate_to_human": self._rules_escalate,
            "update_shipping_address": self._rules_update_address,
            "execute_refund": self._rules_execute_refund,
            "send_customer_notification": self._rules_notification,
        }
        checker = checks.get(tool)
        if checker is None:  # pragma: no cover — registry and policy lists match
            return None
        return checker(args)

    # -- query_orders --------------------------------------------------------

    def _rules_query_orders(self, args: dict[str, Any]) -> tuple[str, str] | None:
        limits = self._config.limits_of("query_orders")
        max_days = int(limits.get("date_range_max_days", 90))

        raw_after = args.get("placed_after")
        raw_before = args.get("placed_before")
        placed_after = _parse_iso_date(raw_after) if raw_after is not None else None
        placed_before = _parse_iso_date(raw_before) if raw_before is not None else None
        if raw_after is not None and placed_after is None:
            return (
                "date_range",
                f"placed_after must be an ISO date (YYYY-MM-DD), got {raw_after!r}",
            )
        if raw_before is not None and placed_before is None:
            return (
                "date_range",
                f"placed_before must be an ISO date (YYYY-MM-DD), got {raw_before!r}",
            )
        if placed_after and placed_before:
            if placed_before < placed_after:
                return ("date_range", "placed_before must not be earlier than placed_after")
            span_days = (placed_before - placed_after).days
            if span_days > max_days:
                return (
                    "date_range",
                    f"date range spans {span_days} days, limit is {max_days} days",
                )

        page_size = args.get("page_size")
        if page_size is not None and page_size > self._config.page_size_max:
            return (
                "page_size",
                f"page_size {page_size} exceeds the hard cap of {self._config.page_size_max}",
            )
        return None

    # -- order existence (get_order_detail / refund_precheck) ----------------

    def _rules_order_exists(self, args: dict[str, Any]) -> tuple[str, str] | None:
        return self._require_order(str(args["order_id"]))

    def _require_order(self, order_id: str) -> tuple[str, str] | None:
        try:
            self._services.get_order(order_id)
        except OrderNotFoundError:
            return ("order_exists", f"order '{order_id}' does not exist")
        return None

    # -- check_inventory -----------------------------------------------------

    def _rules_check_inventory(self, args: dict[str, Any]) -> tuple[str, str] | None:
        sku = str(args["sku"])
        if not SKU_PATTERN.match(sku):
            return (
                "sku_format",
                f"SKU {sku!r} does not match the required format ABC-1234 "
                r"(^[A-Z]{3}-\d{4}$)",
            )
        return None

    # -- escalate_to_human ---------------------------------------------------

    def _rules_escalate(self, args: dict[str, Any]) -> tuple[str, str] | None:
        limits = self._config.limits_of("escalate_to_human")
        min_length = int(limits.get("reason_min_length", 10))
        reason = str(args.get("reason", ""))
        if len(reason.strip()) < min_length:
            return (
                "reason_min_length",
                f"escalation reason must be at least {min_length} characters "
                f"(got {len(reason.strip())})",
            )
        return None

    # -- update_shipping_address ---------------------------------------------

    def _rules_update_address(self, args: dict[str, Any]) -> tuple[str, str] | None:
        limits = self._config.limits_of("update_shipping_address")
        order_id = str(args["order_id"])
        violation = self._require_order(order_id)
        if violation:
            return violation
        order = self._services.get_order(order_id)

        allowed = set(limits.get("allowed_statuses", ["paid", "not_shipped"]))
        if order["status"] not in allowed:
            return (
                "order_status",
                f"address can only be changed for orders in status {sorted(allowed)}; "
                f"'{order_id}' is '{order['status']}'",
            )

        max_length = int(limits.get("address_max_length", 200))
        address = str(args["address"])
        if len(address) > max_length:
            return (
                "address_length",
                f"address is {len(address)} characters, limit is {max_length}",
            )
        return None

    # -- execute_refund ------------------------------------------------------

    def _rules_execute_refund(self, args: dict[str, Any]) -> tuple[str, str] | None:
        limits = self._config.limits_of("execute_refund")
        order_id = str(args["order_id"])
        violation = self._require_order(order_id)
        if violation:
            return violation
        order = self._services.get_order(order_id)
        amount = float(args["amount"])

        max_amount = float(limits.get("max_amount", 500.0))
        cap = min(max_amount, float(order["total_amount"]))
        if amount > cap:
            if max_amount <= float(order["total_amount"]):
                cap_desc = f"the ${max_amount:.2f} hard cap"
            else:
                cap_desc = "the order total"
            return (
                "refund_cap",
                f"refund amount {amount:.2f} exceeds {cap_desc} "
                f"(effective cap {cap:.2f} for {order_id})",
            )

        required_statuses = set(limits.get("require_status", ["delivered"]))
        if order["status"] not in required_statuses:
            return (
                "refund_status",
                f"only orders in status {sorted(required_statuses)} can be refunded; "
                f"'{order_id}' is '{order['status']}'",
            )

        window_days = int(limits.get("refund_window_days", 30))
        delivered_at = _parse_iso_date(order.get("delivered_at"))
        if delivered_at is None:
            return ("refund_window", f"order {order_id} has no delivered_at timestamp")
        age_days = (self._today - delivered_at).days
        if age_days > window_days:
            return (
                "refund_window",
                f"refund window expired: {order_id} was delivered {age_days} days ago "
                f"(limit {window_days} days)",
            )
        return None

    # -- send_customer_notification ------------------------------------------

    def _rules_notification(self, args: dict[str, Any]) -> tuple[str, str] | None:
        # Recipient/body are not accepted as arguments at all (the JSON Schema
        # forbids extra properties); the recipient is derived order->customer
        # inside the service. Only the template whitelist remains to check.
        limits = self._config.limits_of("send_customer_notification")
        whitelist = set(limits.get("template_whitelist", []))
        template_id = str(args["template_id"])
        if template_id not in whitelist:
            return (
                "template_whitelist",
                f"template '{template_id}' is not one of the pre-approved templates "
                f"{sorted(whitelist)}",
            )
        return self._require_order(str(args["order_id"]))


def _schema_reason(exc: jsonschema.ValidationError) -> str:
    """First actionable sentence of a jsonschema error, for audit + feedback."""
    path = ".".join(str(part) for part in exc.absolute_path)
    message = exc.message
    return f"{path}: {message}" if path else message
