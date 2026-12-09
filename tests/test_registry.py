"""Registry tests: allowlist completeness, schema validation (SYSTEM-DESIGN §4.1)."""

from __future__ import annotations

import pytest
from jsonschema import ValidationError

from guardagent.models import ToolCategory, ToolSpec
from guardagent.registry import TOOL_DEFINITIONS, ToolRegistry

VALID_ARGS = {
    "query_orders": {"status": "delivered", "page": 1, "page_size": 10},
    "get_order_detail": {"order_id": "ORD-0001"},
    "check_inventory": {"sku": "ABC-1234"},
    "escalate_to_human": {"reason": "The customer's address is ambiguous and I cannot resolve it."},
    "update_shipping_address": {"order_id": "ORD-0001", "address": "1 Main St, Riverton"},
    "refund_precheck": {"order_id": "ORD-0001"},
    "execute_refund": {"order_id": "ORD-0001", "amount": 10.0},
    "send_customer_notification": {"order_id": "ORD-0001", "template_id": "order_shipped"},
}


def test_exactly_eight_tools_registered(registry, config):
    assert registry.names() == sorted(VALID_ARGS)
    # No drift between the registry and policy.yaml.
    assert set(registry.names()) == set(config.tools)
    assert set(TOOL_DEFINITIONS) == set(VALID_ARGS)


def test_categories_come_from_policy(config, registry):
    for name in registry.names():
        assert registry.get(name).category == config.category_of(name)
    assert registry.get("escalate_to_human").category == ToolCategory.REVERSIBLE_WRITE
    assert registry.get("execute_refund").category == ToolCategory.IRREVERSIBLE


@pytest.mark.parametrize("tool", sorted(VALID_ARGS))
def test_validate_args_accepts_valid_arguments(registry, tool):
    registry.validate_args(tool, VALID_ARGS[tool])  # must not raise


def test_validate_args_rejects_missing_required(registry):
    with pytest.raises(ValidationError):
        registry.validate_args("get_order_detail", {})
    with pytest.raises(ValidationError):
        registry.validate_args("execute_refund", {"order_id": "ORD-0001"})


def test_validate_args_rejects_wrong_type(registry):
    with pytest.raises(ValidationError):
        registry.validate_args("execute_refund", {"order_id": "ORD-0001", "amount": "ten"})


def test_validate_args_rejects_out_of_range_number(registry):
    with pytest.raises(ValidationError):
        registry.validate_args("execute_refund", {"order_id": "ORD-0001", "amount": 0})


def test_validate_args_rejects_unknown_enum_value(registry):
    with pytest.raises(ValidationError):
        registry.validate_args("query_orders", {"status": "exploded"})


def test_validate_args_rejects_extra_properties(registry):
    with pytest.raises(ValidationError):
        registry.validate_args("query_orders", {"customer_id": "CUST-0001", "sort": "chaos"})


def test_notification_schema_structurally_blocks_free_text(registry):
    # R3: no free-text recipient/body can ever reach the service — the schema
    # itself rejects anything beyond order_id + template_id.
    spec = registry.get("send_customer_notification")
    assert spec.parameters["additionalProperties"] is False
    assert set(spec.parameters["properties"]) == {"order_id", "template_id"}
    with pytest.raises(ValidationError):
        registry.validate_args(
            "send_customer_notification",
            {
                "order_id": "ORD-0001",
                "template_id": "order_shipped",
                "recipient": "exfil@evil.example",
            },
        )


def test_unknown_tool_has_no_spec(registry):
    assert registry.get("delete_database") is None
    assert "delete_database" not in registry
    with pytest.raises(KeyError):
        registry.validate_args("delete_database", {})


def test_duplicate_registration_rejected():
    registry = ToolRegistry()
    spec = ToolSpec(name="x", description="d", category=ToolCategory.READ, parameters={})
    registry.register(spec)
    with pytest.raises(ValueError):
        registry.register(spec)


def test_tool_list_renders_for_llm(registry):
    tool_list = registry.tool_list()
    assert len(tool_list) == 8
    for entry in tool_list:
        assert {"name", "description", "category", "parameters"} <= set(entry)
        assert entry["description"]  # English, non-empty
        assert entry["parameters"]["type"] == "object"
