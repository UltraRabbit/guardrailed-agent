"""Small helpers shared by the test modules."""

from __future__ import annotations

from typing import Any

from guardagent.models import ToolCall
from guardagent.services import MockBusinessService


def order_with_status(services: MockBusinessService, status: str) -> dict[str, Any]:
    """First order in the given status (the fixture dataset guarantees one)."""
    orders = services.list_orders(status=status, limit=1)
    assert orders, f"fixture dataset has no '{status}' order"
    return orders[0]


def call(tool: str, **args: Any) -> ToolCall:
    return ToolCall(tool=tool, args=args)
