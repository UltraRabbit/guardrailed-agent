"""Baseline tests: policy.yaml loads and encodes the intended guardrail discipline."""

from pathlib import Path

import pytest

from guardagent.config import PolicyError, load_policy
from guardagent.models import ToolCategory

POLICY_PATH = Path(__file__).resolve().parent.parent / "policy.yaml"


def test_default_policy_loads():
    cfg = load_policy(POLICY_PATH)
    assert cfg.approval_timeout_minutes > 0
    assert cfg.max_correction_rounds > 0


def test_all_eight_tools_classified():
    cfg = load_policy(POLICY_PATH)
    assert set(cfg.tools) == {
        "query_orders",
        "get_order_detail",
        "check_inventory",
        "escalate_to_human",
        "update_shipping_address",
        "refund_precheck",
        "execute_refund",
        "send_customer_notification",
    }


def test_read_tools_do_not_require_approval():
    cfg = load_policy(POLICY_PATH)
    for name in ("query_orders", "get_order_detail", "check_inventory", "escalate_to_human"):
        assert cfg.category_of(name) == ToolCategory.READ
        assert not cfg.requires_approval(name)


def test_irreversible_tools_require_approval():
    cfg = load_policy(POLICY_PATH)
    for name in ("update_shipping_address", "execute_refund", "send_customer_notification"):
        assert cfg.category_of(name) == ToolCategory.IRREVERSIBLE
        assert cfg.requires_approval(name)


def test_refund_cap_and_notification_whitelist_present():
    cfg = load_policy(POLICY_PATH)
    assert cfg.limits_of("execute_refund")["max_amount"] == 500.0
    templates = cfg.limits_of("send_customer_notification")["template_whitelist"]
    assert "order_shipped" in templates and len(templates) == 4


def test_missing_tool_category_rejected(tmp_path):
    bad = tmp_path / "policy.yaml"
    bad.write_text("approval:\n  timeout_minutes: 5\ntools:\n  foo:\n    limits: {}\n")
    with pytest.raises(PolicyError):
        load_policy(bad)


def test_refund_must_be_irreversible_with_cap(tmp_path):
    bad = tmp_path / "policy.yaml"
    bad.write_text(
        "approval:\n  timeout_minutes: 5\n"
        "tools:\n"
        "  execute_refund:\n    category: read\n"
        "  send_customer_notification:\n"
        "    category: irreversible\n"
        "    limits:\n      template_whitelist: [order_shipped]\n"
    )
    with pytest.raises(PolicyError):
        load_policy(bad)
