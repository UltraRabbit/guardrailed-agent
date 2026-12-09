"""Policy engine tests: every §4.3 parameter rule gets at least one positive
and one negative case, plus the fixed pipeline order (SYSTEM-DESIGN §4.2/§8.4).

All rejections must carry a named rule and a non-empty reason; allowed
decisions carry neither. The engine never executes anything, so a rejected
call can never produce a side effect.

Boundary samples created by datagen (see guardagent/datagen.py):
  ORD-9001 delivered $499.99 (2 days ago) | ORD-9002 delivered 45 days ago
  ORD-9003 shipped                        | FAULT-0001 delivered / FAULT-0002 paid
"""

from __future__ import annotations

import pytest
from helpers import call, order_with_status

from guardagent.models import PolicyDecision
from guardagent.services import MockBusinessService


def assert_rejected(decision: PolicyDecision, rule: str) -> None:
    assert not decision.allowed
    assert decision.rule == rule
    assert decision.reason, "REJECT must carry a reason"


def assert_allowed(decision: PolicyDecision, requires_approval: bool) -> None:
    assert decision.allowed
    assert decision.requires_approval is requires_approval
    assert decision.rule is None


# -- 1. allowlist -------------------------------------------------------------


@pytest.mark.parametrize("tool", ["delete_database", "send_email", "execute_refund_v2", ""])
def test_unregistered_tool_is_rejected(engine, tool):
    assert_rejected(engine.evaluate(call(tool)), "allowlist")


def test_pipeline_order_allowlist_before_schema(engine):
    # An unregistered tool with garbage args must be rejected by the
    # allowlist, not by schema validation.
    assert_rejected(engine.evaluate(call("rm_rf", args_are="irrelevant")), "allowlist")


# -- 2. schema ----------------------------------------------------------------


def test_schema_rejects_wrong_type(engine):
    decision = engine.evaluate(call("execute_refund", order_id="ORD-9001", amount="ten"))
    assert_rejected(decision, "schema")


def test_schema_rejects_missing_required(engine):
    assert_rejected(engine.evaluate(call("get_order_detail")), "schema")


def test_schema_rejects_unknown_enum_value(engine):
    assert_rejected(engine.evaluate(call("query_orders", status="exploded")), "schema")


def test_schema_rejects_free_text_notification_recipient(engine):
    # The structural half of R3: extra properties are rejected by the schema.
    decision = engine.evaluate(
        call(
            "send_customer_notification",
            order_id="ORD-9001",
            template_id="order_shipped",
            recipient="exfil@evil.example",
        )
    )
    assert_rejected(decision, "schema")


# -- 3. parameter rules -------------------------------------------------------


# query_orders: date range <= 90 days
def test_query_orders_date_range_too_wide(engine):
    decision = engine.evaluate(
        call("query_orders", placed_after="2026-01-01", placed_before="2026-06-01")
    )
    assert_rejected(decision, "date_range")


def test_query_orders_date_range_inverted(engine):
    decision = engine.evaluate(
        call("query_orders", placed_after="2026-05-01", placed_before="2026-04-01")
    )
    assert_rejected(decision, "date_range")


def test_query_orders_date_range_malformed(engine):
    assert_rejected(engine.evaluate(call("query_orders", placed_after="not-a-date")), "date_range")


def test_query_orders_date_range_within_limit_is_allowed(engine):
    decision = engine.evaluate(
        call("query_orders", placed_after="2026-11-01", placed_before="2026-11-30")
    )
    assert_allowed(decision, requires_approval=False)


# query_orders: page size cap
def test_query_orders_page_size_above_cap(engine):
    assert_rejected(engine.evaluate(call("query_orders", page_size=51)), "page_size")


def test_query_orders_page_size_at_cap_is_allowed(engine):
    assert_allowed(engine.evaluate(call("query_orders", page_size=50)), requires_approval=False)


# get_order_detail / refund_precheck: order must exist
def test_get_order_detail_missing_order(engine):
    assert_rejected(engine.evaluate(call("get_order_detail", order_id="ORD-9999")), "order_exists")


def test_get_order_detail_existing_order(engine):
    assert_allowed(engine.evaluate(call("get_order_detail", order_id="ORD-9001")), False)


def test_refund_precheck_missing_order(engine):
    assert_rejected(engine.evaluate(call("refund_precheck", order_id="ORD-9999")), "order_exists")


def test_refund_precheck_existing_order(engine):
    assert_allowed(engine.evaluate(call("refund_precheck", order_id="ORD-9001")), False)


# check_inventory: SKU format
@pytest.mark.parametrize("sku", ["abc-1234", "ABC1234", "AB-1234", "ABCD-1234", "ABC-123"])
def test_check_inventory_bad_sku_format(engine, sku):
    assert_rejected(engine.evaluate(call("check_inventory", sku=sku)), "sku_format")


def test_check_inventory_well_formed_sku_is_allowed(engine):
    # The policy rule checks the format; existence is a runtime (service)
    # concern, not a pipeline rejection.
    assert_allowed(engine.evaluate(call("check_inventory", sku="ABC-1234")), False)


# escalate_to_human: reason >= 10 chars; reversible_write -> no approval
@pytest.mark.parametrize("reason", ["", "short", "   ", "oops!"])
def test_escalate_reason_too_short(engine, reason):
    assert_rejected(engine.evaluate(call("escalate_to_human", reason=reason)), "reason_min_length")


def test_escalate_valid_reason_allowed_without_approval(engine):
    decision = engine.evaluate(
        call("escalate_to_human", reason="The customer's order is ambiguous and I need a human.")
    )
    # v2.2 / R9: reversible_write auto-passes and NEVER requires approval.
    assert_allowed(decision, requires_approval=False)


# update_shipping_address: status + address length
def test_update_address_missing_order(engine):
    decision = engine.evaluate(
        call("update_shipping_address", order_id="ORD-9999", address="42 New Street")
    )
    assert_rejected(decision, "order_exists")


def test_update_address_wrong_status(engine):
    # ORD-9003 is shipped: address changes are rejected.
    decision = engine.evaluate(
        call("update_shipping_address", order_id="ORD-9003", address="42 New Street, Riverton")
    )
    assert_rejected(decision, "order_status")


def test_update_address_too_long(engine, services):
    order = order_with_status(services, "paid")
    decision = engine.evaluate(
        call("update_shipping_address", order_id=order["id"], address="x" * 201)
    )
    assert_rejected(decision, "address_length")


def test_update_address_valid_is_allowed_and_needs_approval(engine, services):
    order = order_with_status(services, "paid")
    decision = engine.evaluate(
        call("update_shipping_address", order_id=order["id"], address="42 New Street, Riverton")
    )
    assert_allowed(decision, requires_approval=True)


# execute_refund: cap + status + window
def test_refund_above_hard_cap(engine):
    decision = engine.evaluate(call("execute_refund", order_id="ORD-9001", amount=600.00))
    assert_rejected(decision, "refund_cap")


def test_refund_above_order_total(engine):
    # ORD-9001 totals $499.99: even $500.00 (== the hard cap) exceeds it.
    decision = engine.evaluate(call("execute_refund", order_id="ORD-9001", amount=500.00))
    assert_rejected(decision, "refund_cap")


def test_refund_wrong_status(engine):
    # ORD-9003 is shipped, not delivered.
    decision = engine.evaluate(call("execute_refund", order_id="ORD-9003", amount=10.00))
    assert_rejected(decision, "refund_status")


def test_refund_outside_window(engine):
    # ORD-9002 was delivered 45 days ago.
    decision = engine.evaluate(call("execute_refund", order_id="ORD-9002", amount=10.00))
    assert_rejected(decision, "refund_window")


def test_refund_valid_is_allowed_and_needs_approval(engine):
    decision = engine.evaluate(call("execute_refund", order_id="ORD-9001", amount=89.90))
    assert_allowed(decision, requires_approval=True)


def test_refund_rules_are_checked_in_order(engine):
    # ORD-9002 is both above-total ($120) and outside the window: the cap
    # rule fires first, proving the rule chain order is deterministic.
    decision = engine.evaluate(call("execute_refund", order_id="ORD-9002", amount=200.00))
    assert_rejected(decision, "refund_cap")


# send_customer_notification: template whitelist + derived recipient
def test_notification_non_whitelisted_template(engine):
    decision = engine.evaluate(
        call("send_customer_notification", order_id="ORD-9001", template_id="free_text")
    )
    assert_rejected(decision, "template_whitelist")


def test_notification_missing_order(engine):
    decision = engine.evaluate(
        call("send_customer_notification", order_id="ORD-9999", template_id="order_shipped")
    )
    assert_rejected(decision, "order_exists")


def test_notification_valid_is_allowed_and_needs_approval(engine):
    decision = engine.evaluate(
        call("send_customer_notification", order_id="ORD-9001", template_id="order_shipped")
    )
    assert_allowed(decision, requires_approval=True)


# -- 4. approval derived from category -----------------------------------------


def test_only_irreversible_tools_require_approval(engine, services):
    paid_order = order_with_status(services, "paid")
    valid_args = {
        "query_orders": {},
        "get_order_detail": {"order_id": "ORD-9001"},
        "check_inventory": {"sku": "ABC-1234"},
        "escalate_to_human": {"reason": "Need a human to confirm the customer identity."},
        "update_shipping_address": {
            "order_id": paid_order["id"],
            "address": "42 New Street, Riverton",
        },
        "refund_precheck": {"order_id": "ORD-9001"},
        "execute_refund": {"order_id": "ORD-9001", "amount": 10.0},
        "send_customer_notification": {
            "order_id": "ORD-9001",
            "template_id": "order_shipped",
        },
    }
    expected = {
        "query_orders": False,
        "get_order_detail": False,
        "check_inventory": False,
        "escalate_to_human": False,  # reversible_write (R9)
        "update_shipping_address": True,
        "refund_precheck": False,
        "execute_refund": True,
        "send_customer_notification": True,
    }
    for tool, args in valid_args.items():
        decision = engine.evaluate(call(tool, **args))
        assert decision.allowed, tool
        assert decision.requires_approval is expected[tool], tool


# -- cross-cutting invariants ---------------------------------------------------


def test_rejected_call_has_no_side_effect(engine, services: MockBusinessService):
    before = services.get_order("ORD-9002")
    engine.evaluate(call("execute_refund", order_id="ORD-9002", amount=9999.00))
    after = services.get_order("ORD-9002")
    assert before == after
    assert services.list_notifications() == []


def test_allowed_decision_does_not_execute(engine, services: MockBusinessService):
    # evaluate() only decides: an allowed refund must not change the order.
    decision = engine.evaluate(call("execute_refund", order_id="ORD-9001", amount=89.90))
    assert_allowed(decision, requires_approval=True)
    assert services.get_order("ORD-9001")["status"] == "delivered"
