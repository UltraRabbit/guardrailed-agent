"""Service-layer tests: the third line of defense (SYSTEM-DESIGN §4.4/§8.4).

These tests call the mock service *directly*, bypassing the policy pipeline,
and assert that illegal state transitions and precondition violations are
rejected by the service itself — and that fault-injected FAULT- orders fail
deterministically without side effects.
"""

from __future__ import annotations

import sqlite3

import pytest
from helpers import order_with_status

from guardagent.services import (
    GuardAgentServiceError,
    InventoryNotFoundError,
    MockBusinessService,
    OrderNotFoundError,
    ServiceStateError,
    TemplateNotAllowedError,
    ToolError,
    ToolTimeout,
)

# -- state machine -----------------------------------------------------------


def test_state_machine_allows_legal_chain(services):
    order = order_with_status(services, "pending_payment")
    for next_status in ("paid", "not_shipped", "shipped", "delivered", "refunded"):
        updated = services.advance_order_status(order["id"], next_status)
        assert updated["status"] == next_status


@pytest.mark.parametrize(
    ("from_status", "to_status"),
    [
        ("delivered", "paid"),
        ("delivered", "cancelled"),
        ("shipped", "cancelled"),
        ("cancelled", "paid"),
        ("refunded", "delivered"),
        ("pending_payment", "shipped"),
    ],
)
def test_state_machine_rejects_illegal_transitions(services, from_status, to_status):
    order = order_with_status(services, from_status)
    with pytest.raises(ServiceStateError):
        services.advance_order_status(order["id"], to_status)
    # unchanged after the rejected transition
    assert services.get_order(order["id"])["status"] == from_status


def test_state_machine_rejects_unknown_status(services):
    order = order_with_status(services, "paid")
    with pytest.raises(ServiceStateError):
        services.advance_order_status(order["id"], "exploded")


# -- update_shipping_address -------------------------------------------------


def test_update_shipping_address_allowed_for_paid_and_not_shipped(services):
    for status in ("paid", "not_shipped"):
        order = order_with_status(services, status)
        updated = services.update_shipping_address(order["id"], "42 New Street, Riverton")
        assert updated["shipping_address"] == "42 New Street, Riverton"


@pytest.mark.parametrize("status", ["shipped", "delivered", "cancelled", "pending_payment"])
def test_update_shipping_address_rejected_for_other_statuses(services, status):
    order = order_with_status(services, status)
    with pytest.raises(ServiceStateError):
        services.update_shipping_address(order["id"], "42 New Street, Riverton")
    assert services.get_order(order["id"])["shipping_address"] != "42 New Street, Riverton"


def test_update_shipping_address_missing_order(services):
    with pytest.raises(OrderNotFoundError):
        services.update_shipping_address("ORD-9999", "42 New Street, Riverton")


def test_update_shipping_address_rejects_overlong(services):
    order = order_with_status(services, "paid")
    with pytest.raises(ServiceStateError, match="exceeds"):
        services.update_shipping_address(order["id"], "x" * 201)


# -- execute_refund ----------------------------------------------------------


def test_execute_refund_success(services):
    # ORD-9001: delivered, $499.99 total, delivered 2 days ago.
    updated = services.execute_refund("ORD-9001", 100.00)
    assert updated["status"] == "refunded"


def test_execute_refund_rejected_above_order_total(services):
    # ORD-9002: total $120.00 — also outside the window, but the amount
    # check fires first and must reject on its own.
    with pytest.raises(ServiceStateError, match="exceeds the order total"):
        services.execute_refund("ORD-9002", 150.00)


def test_execute_refund_rejected_above_hard_cap(services):
    # Use a delivered order whose total exceeds the $500 hard cap, so the
    # amount check passes the "≤ total" gate and trips the cap itself.
    delivered = services.list_orders(status="delivered", limit=250)
    big = next(order for order in delivered if order["total_amount"] > 500.01)
    with pytest.raises(ServiceStateError, match="hard cap"):
        services.execute_refund(big["id"], 500.01)


def test_execute_refund_rejected_outside_window(services):
    # ORD-9002: delivered 45 days ago -> outside the 30-day window.
    with pytest.raises(ServiceStateError, match="window"):
        services.execute_refund("ORD-9002", 10.00)


def test_execute_refund_rejected_for_wrong_status(services):
    # ORD-9003 is shipped, not delivered.
    with pytest.raises(ServiceStateError, match="only delivered"):
        services.execute_refund("ORD-9003", 10.00)


def test_execute_refund_rejects_non_positive_amount(services):
    with pytest.raises(ServiceStateError, match="positive"):
        services.execute_refund("ORD-9001", 0)


# -- fault injection ---------------------------------------------------------


def test_fault_order_refund_raises_timeout_without_side_effect(services):
    with pytest.raises(ToolTimeout):
        services.execute_refund("FAULT-0001", 50.00)
    assert services.get_order("FAULT-0001")["status"] == "delivered"


def test_fault_order_address_update_raises_tool_error(services):
    original = services.get_order("FAULT-0002")["shipping_address"]
    with pytest.raises(ToolError):
        services.update_shipping_address("FAULT-0002", "42 New Street, Riverton")
    assert services.get_order("FAULT-0002")["shipping_address"] == original


# -- send_customer_notification ----------------------------------------------


def test_notification_success_derives_recipient_from_order(services):
    order = order_with_status(services, "delivered")
    customer = services.get_customer(order["customer_id"])
    result = services.send_customer_notification(order["id"], "order_shipped")
    assert result["sent"] is True
    assert result["recipient"] == customer["email"]
    sent = services.list_notifications()
    assert len(sent) == 1
    assert sent[0]["order_id"] == order["id"]


def test_notification_rejects_non_whitelisted_template(services):
    order = order_with_status(services, "delivered")
    with pytest.raises(TemplateNotAllowedError):
        services.send_customer_notification(order["id"], "free_text_broadcast")
    assert services.list_notifications() == []


def test_notification_rejects_missing_order(services):
    with pytest.raises(OrderNotFoundError):
        services.send_customer_notification("ORD-9999", "order_shipped")


# -- read APIs and database hygiene -------------------------------------------


def test_get_order_parses_items(services):
    order = services.get_order("ORD-9001")
    assert isinstance(order["items"], list)
    assert all({"sku", "qty", "unit_price"} <= set(item) for item in order["items"])
    total = round(sum(item["qty"] * item["unit_price"] for item in order["items"]), 2)
    assert total == order["total_amount"] == 499.99


def test_list_orders_filters_and_limits(services):
    orders = services.list_orders(status="delivered", limit=5)
    assert 0 < len(orders) <= 5
    assert all(order["status"] == "delivered" for order in orders)


def test_list_orders_rejects_unknown_status_filter(services):
    with pytest.raises(ServiceStateError):
        services.list_orders(status="exploded")


def test_get_inventory_found_and_missing(services, dataset):
    sku = dataset["inventory"][0]["sku"]
    assert services.get_inventory(sku)["sku"] == sku
    with pytest.raises(InventoryNotFoundError):
        services.get_inventory("ZZZ-9999")


def test_service_requires_initialized_database(tmp_path):
    with pytest.raises(GuardAgentServiceError):
        MockBusinessService(tmp_path / "missing.db")
    empty_db = tmp_path / "empty.db"
    sqlite3.connect(empty_db).close()  # creates a zero-table database file
    with pytest.raises(GuardAgentServiceError, match="not initialized"):
        MockBusinessService(empty_db)
