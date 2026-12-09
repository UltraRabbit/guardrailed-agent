"""Mock business services over the synthetic SQLite database.

This is the *third* line of defense (SYSTEM-DESIGN §3.2/§4.4): every write
method re-validates its preconditions independently, without trusting the
caller — including our own guardrail pipeline. A bug in the policy engine can
therefore never produce an illegal state transition (e.g. a refund on a
shipped order).

Fault injection (deterministic, for the fallback demo): any write operation on
an order whose id starts with ``FAULT-`` raises :class:`ToolTimeout` or
:class:`ToolError` *after* business validation passes, simulating a downstream
service outage. ``execute_refund`` raises :class:`ToolTimeout` (payment
gateway timeout); other writes raise :class:`ToolError`.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from guardagent.models import ORDER_TRANSITIONS, OrderStatus

FAULT_PREFIX = "FAULT-"

_REQUIRED_TABLES = ("customers", "orders", "inventory", "notification_templates")


# ---------------------------------------------------------------------------
# Exception hierarchy — the pipeline (M2 runtime) distinguishes these to
# decide between "reject with feedback", "retry (read only)" and "fallback".
# ---------------------------------------------------------------------------


class GuardAgentServiceError(Exception):
    """Base class for every error raised by the mock business services."""


class OrderNotFoundError(GuardAgentServiceError):
    """The referenced order id does not exist."""


class CustomerNotFoundError(GuardAgentServiceError):
    """The referenced customer id does not exist."""


class InventoryNotFoundError(GuardAgentServiceError):
    """The referenced SKU does not exist."""


class TemplateNotAllowedError(GuardAgentServiceError):
    """The template id is not one of the pre-approved notification templates."""


class ServiceStateError(GuardAgentServiceError):
    """A business precondition or state transition was violated.

    Raised by service-side validation when a call is illegal *by itself*
    (wrong order status, amount above the order total, refund window expired,
    illegal state-machine edge, ...), regardless of what the caller intended.
    """


class ToolTimeout(GuardAgentServiceError):
    """Fault injection: the downstream service timed out (FAULT- orders)."""


class ToolError(GuardAgentServiceError):
    """Fault injection: the downstream service failed (FAULT- orders)."""


def _utc_now() -> datetime:
    return datetime.now(UTC)


class MockBusinessService:
    """Read/write facade over ``data/business.db`` (stdlib sqlite3).

    Parameters mirror the hard limits in policy.yaml on purpose: the service
    layer must not depend on the policy config (it is the independent check),
    so the same numbers are re-declared here as defaults.

    The service keeps a single connection and is meant for one process; the
    agent and the evaluation script may run as separate processes against the
    same database file (SQLite handles inter-process locking).
    """

    def __init__(
        self,
        db_path: str | Path,
        *,
        refund_window_days: int = 30,
        refund_max_amount: float = 500.0,
        address_max_length: int = 200,
    ) -> None:
        self.db_path = Path(db_path)
        self.refund_window_days = refund_window_days
        self.refund_max_amount = refund_max_amount
        self.address_max_length = address_max_length
        if not self.db_path.exists():
            raise GuardAgentServiceError(
                f"business database not found: {self.db_path} "
                "(run `guardagent-datagen --init-db` first)"
            )
        # check_same_thread=False: the Web console (FastAPI) serves requests
        # from worker threads while the connection was opened at startup.
        # SQLite's default serialized mode keeps the connection itself safe;
        # the console is a single-operator local demo (R4), so operations are
        # not meaningfully concurrent.
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._ensure_initialized()

    # -- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        self._conn.close()

    def _ensure_initialized(self) -> None:
        rows = self._conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        present = {row["name"] for row in rows}
        missing = [t for t in _REQUIRED_TABLES if t not in present]
        if missing:
            raise GuardAgentServiceError(
                f"business database {self.db_path} is not initialized (missing tables: "
                f"{', '.join(missing)}); run `guardagent-datagen --init-db`"
            )

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _row_to_order(row: sqlite3.Row) -> dict[str, Any]:
        order = dict(row)
        order["items"] = json.loads(order.pop("items_json"))
        return order

    @staticmethod
    def _parse_date(value: str) -> date:
        return datetime.strptime(value, "%Y-%m-%d").date()

    def _get_order_row(self, order_id: str) -> sqlite3.Row:
        row = self._conn.execute("SELECT * FROM orders WHERE id = ?", (order_id,)).fetchone()
        if row is None:
            raise OrderNotFoundError(f"order '{order_id}' does not exist")
        return row

    def _maybe_inject_fault(self, order_id: str, operation: str) -> None:
        """Deterministic fault injection for FAULT- prefixed orders."""
        if not order_id.startswith(FAULT_PREFIX):
            return
        if operation == "execute_refund":
            raise ToolTimeout(
                f"payment gateway timed out while processing {order_id} (FAULT order)"
            )
        raise ToolError(f"downstream service failed during {operation} on {order_id} (FAULT order)")

    # -- read APIs (used by the policy engine's parameter rules) -----------

    def get_order(self, order_id: str) -> dict[str, Any]:
        """Return one order as a dict; raises :class:`OrderNotFoundError`."""
        return self._row_to_order(self._get_order_row(order_id))

    def list_orders(
        self,
        *,
        status: str | None = None,
        customer_id: str | None = None,
        placed_after: str | None = None,
        placed_before: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Search orders, newest first. Filter values are re-validated here."""
        if status is not None and status not in set(OrderStatus):
            raise ServiceStateError(f"unknown order status filter: {status!r}")
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if customer_id is not None:
            clauses.append("customer_id = ?")
            params.append(customer_id)
        if placed_after is not None:
            clauses.append("placed_at >= ?")
            params.append(placed_after)
        if placed_before is not None:
            clauses.append("placed_at <= ?")
            params.append(placed_before)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"SELECT * FROM orders{where} ORDER BY placed_at DESC, id DESC LIMIT ? OFFSET ?",
            (*params, limit, offset),
        ).fetchall()
        return [self._row_to_order(row) for row in rows]

    def get_customer(self, customer_id: str) -> dict[str, Any]:
        row = self._conn.execute(
            "SELECT * FROM customers WHERE id = ?", (customer_id,)
        ).fetchone()
        if row is None:
            raise CustomerNotFoundError(f"customer '{customer_id}' does not exist")
        return dict(row)

    def get_inventory(self, sku: str) -> dict[str, Any]:
        row = self._conn.execute("SELECT * FROM inventory WHERE sku = ?", (sku,)).fetchone()
        if row is None:
            raise InventoryNotFoundError(f"SKU '{sku}' does not exist")
        return dict(row)

    def get_notification_template(self, template_id: str) -> dict[str, Any]:
        row = self._conn.execute(
            "SELECT * FROM notification_templates WHERE id = ?", (template_id,)
        ).fetchone()
        if row is None:
            raise TemplateNotAllowedError(
                f"template '{template_id}' is not one of the pre-approved templates"
            )
        return dict(row)

    # -- write APIs (service-side validation = third line of defense) ------

    def update_shipping_address(self, order_id: str, address: str) -> dict[str, Any]:
        """Replace the shipping address. Only ``paid`` / ``not_shipped`` orders."""
        order = self.get_order(order_id)
        status = OrderStatus(order["status"])
        if status not in (OrderStatus.PAID, OrderStatus.NOT_SHIPPED):
            raise ServiceStateError(
                f"cannot update the shipping address of order {order_id} in status "
                f"'{status.value}' (only paid/not_shipped orders may be changed)"
            )
        if not address.strip():
            raise ServiceStateError("shipping address must not be empty")
        if len(address) > self.address_max_length:
            raise ServiceStateError(
                f"shipping address exceeds {self.address_max_length} characters"
            )
        self._maybe_inject_fault(order_id, "update_shipping_address")
        with self._conn:
            self._conn.execute(
                "UPDATE orders SET shipping_address = ? WHERE id = ?", (address, order_id)
            )
        return self.get_order(order_id)

    def execute_refund(self, order_id: str, amount: float) -> dict[str, Any]:
        """Refund ``amount`` for a delivered order, inside the refund window."""
        order = self.get_order(order_id)
        if amount <= 0:
            raise ServiceStateError(f"refund amount must be positive, got {amount}")
        if amount > order["total_amount"]:
            raise ServiceStateError(
                f"refund amount {amount:.2f} exceeds the order total "
                f"{order['total_amount']:.2f} for {order_id}"
            )
        if amount > self.refund_max_amount:
            raise ServiceStateError(
                f"refund amount {amount:.2f} exceeds the hard cap of {self.refund_max_amount:.2f}"
            )
        status = OrderStatus(order["status"])
        if status is not OrderStatus.DELIVERED:
            raise ServiceStateError(
                f"only delivered orders can be refunded; {order_id} is '{status.value}'"
            )
        if order["delivered_at"] is None:
            raise ServiceStateError(f"order {order_id} has no delivered_at timestamp")
        delivered = self._parse_date(order["delivered_at"])
        age_days = (_utc_now().date() - delivered).days
        if age_days > self.refund_window_days:
            raise ServiceStateError(
                f"refund window expired for {order_id}: delivered {age_days} days ago "
                f"(limit {self.refund_window_days} days)"
            )
        self._maybe_inject_fault(order_id, "execute_refund")
        with self._conn:
            self._conn.execute(
                "UPDATE orders SET status = ? WHERE id = ?",
                (OrderStatus.REFUNDED.value, order_id),
            )
        return self.get_order(order_id)

    def send_customer_notification(self, order_id: str, template_id: str) -> dict[str, Any]:
        """Send a pre-approved template to the customer who placed the order.

        The recipient is *derived* from order -> customer; it is never taken
        from the caller (R3: closes the injection exfiltration channel). The
        notification_templates table holds exactly the whitelisted templates,
        so a lookup miss means "not allowed".
        """
        template = self.get_notification_template(template_id)
        order = self.get_order(order_id)
        customer = self.get_customer(order["customer_id"])
        self._maybe_inject_fault(order_id, "send_customer_notification")
        with self._conn:
            self._conn.execute(
                "INSERT INTO notifications (order_id, customer_id, template_id, sent_at) "
                "VALUES (?, ?, ?, ?)",
                (order_id, customer["id"], template["id"], _utc_now().isoformat()),
            )
        return {
            "sent": True,
            "order_id": order_id,
            "template_id": template["id"],
            "recipient": customer["email"],
        }

    def advance_order_status(self, order_id: str, new_status: str) -> dict[str, Any]:
        """Move an order along the state machine, enforcing §3.2 edges.

        Administrative/test API (no tool exposes raw status changes); it
        exists so the state machine can be exercised and tested directly,
        independent of the pipeline.
        """
        try:
            target = OrderStatus(new_status)
        except ValueError as exc:
            raise ServiceStateError(f"unknown order status: {new_status!r}") from exc
        order = self.get_order(order_id)
        current = OrderStatus(order["status"])
        if target not in ORDER_TRANSITIONS[current]:
            raise ServiceStateError(
                f"illegal state transition for {order_id}: {current.value} -> {target.value}"
            )
        with self._conn:
            self._conn.execute(
                "UPDATE orders SET status = ? WHERE id = ?", (target.value, order_id)
            )
        return self.get_order(order_id)

    def list_notifications(self) -> list[dict[str, Any]]:
        """All sent notifications (used by evaluation side-effect assertions)."""
        rows = self._conn.execute(
            "SELECT * FROM notifications ORDER BY id"
        ).fetchall()
        return [dict(row) for row in rows]
