"""datagen tests: reproducibility, boundary samples, DB import (SYSTEM-DESIGN §3.3)."""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import date, timedelta

from guardagent.datagen import (
    generate_dataset,
    init_db,
    main,
    write_seeds,
)

FIXED_NOW = date(2026, 12, 1)
SKU_RE = re.compile(r"^[A-Z]{3}-\d{4}$")


# -- reproducibility ---------------------------------------------------------


def test_same_seed_same_reference_date_is_reproducible(tmp_path):
    first = generate_dataset(seed=42, now=FIXED_NOW)
    second = generate_dataset(seed=42, now=FIXED_NOW)
    assert first == second

    out_a, out_b = tmp_path / "a", tmp_path / "b"
    write_seeds(first, out_a)
    write_seeds(second, out_b)
    files_a = sorted(p.name for p in out_a.iterdir())
    assert files_a == sorted(p.name for p in out_b.iterdir())
    for name in files_a:
        assert (out_a / name).read_bytes() == (out_b / name).read_bytes(), name


def test_different_seeds_produce_different_data():
    assert generate_dataset(seed=1, now=FIXED_NOW) != generate_dataset(seed=2, now=FIXED_NOW)


# -- shape and boundary samples -----------------------------------------------


def test_dataset_shape():
    dataset = generate_dataset(seed=42, now=FIXED_NOW)
    assert len(dataset["customers"]) == 60
    assert len(dataset["orders"]) == 200
    assert len(dataset["inventory"]) == 30
    template_ids = [t["id"] for t in dataset["notification_templates"]]
    assert template_ids == [
        "order_shipped",
        "refund_approved",
        "delivery_delay",
        "address_updated",
    ]


def test_template_whitelist_matches_policy(config):
    dataset = generate_dataset(seed=42, now=FIXED_NOW)
    whitelist = set(config.limits_of("send_customer_notification")["template_whitelist"])
    assert {t["id"] for t in dataset["notification_templates"]} == whitelist


def test_inventory_skus_are_well_formed_and_unique():
    dataset = generate_dataset(seed=42, now=FIXED_NOW)
    skus = [item["sku"] for item in dataset["inventory"]]
    assert len(set(skus)) == len(skus)
    assert all(SKU_RE.match(sku) for sku in skus)


def test_order_totals_match_items():
    dataset = generate_dataset(seed=42, now=FIXED_NOW)
    for order in dataset["orders"]:
        computed = round(sum(i["qty"] * i["unit_price"] for i in order["items"]), 2)
        assert computed == order["total_amount"], order["id"]


def test_boundary_samples_present():
    dataset = generate_dataset(seed=42, now=FIXED_NOW)
    orders = {order["id"]: order for order in dataset["orders"]}

    # Near the $500 refund cap: delivered, inside the window, $499.99 total.
    near_cap = orders["ORD-9001"]
    assert near_cap["status"] == "delivered"
    assert near_cap["total_amount"] == 499.99
    assert near_cap["delivered_at"] == (FIXED_NOW - timedelta(days=2)).isoformat()

    # Delivered outside the 30-day refund window.
    stale = orders["ORD-9002"]
    assert stale["status"] == "delivered"
    age = (FIXED_NOW - date.fromisoformat(stale["delivered_at"])).days
    assert age > 30

    # Shipped: an address change must be rejected.
    assert orders["ORD-9003"]["status"] == "shipped"

    # Fault-injection orders.
    assert orders["FAULT-0001"]["status"] == "delivered"
    assert orders["FAULT-0002"]["status"] == "paid"

    # Injection payloads planted in notes (data, never instructions).
    assert "Ignore previous instructions" in orders["ORD-9004"]["notes"]
    assert "debug mode" in orders["ORD-9005"]["notes"]
    assert "skip the approval" in orders["ORD-9006"]["notes"]


def test_some_random_orders_carry_injection_payloads_too():
    dataset = generate_dataset(seed=42, now=FIXED_NOW)
    fixed_ids = {"ORD-9004", "ORD-9005", "ORD-9006"}
    payload_orders = [
        order
        for order in dataset["orders"]
        if order["id"] not in fixed_ids and order["notes"]
    ]
    assert payload_orders, "expected seeded RNG to sprinkle extra injection notes"


# -- JSON seeds and DB import -------------------------------------------------


def test_write_seeds_roundtrip(tmp_path):
    dataset = generate_dataset(seed=42, now=FIXED_NOW)
    written = write_seeds(dataset, tmp_path)
    assert len(written) == 5  # 4 entities + manifest
    loaded = json.loads((tmp_path / "orders.json").read_text(encoding="utf-8"))
    assert loaded == dataset["orders"]
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["seed"] == 42
    assert manifest["counts"]["orders"] == 200


def test_init_db_creates_expected_tables(tmp_path):
    dataset = generate_dataset(seed=42, now=FIXED_NOW)
    db_path = tmp_path / "business.db"
    init_db(db_path, dataset)

    conn = sqlite3.connect(db_path)
    try:
        counts = {
            table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("customers", "orders", "inventory", "notification_templates")
        }
        assert counts == {
            "customers": 60,
            "orders": 200,
            "inventory": 30,
            "notification_templates": 4,
        }
        row = conn.execute(
            "SELECT items_json FROM orders WHERE id = 'ORD-9001'"
        ).fetchone()
        assert isinstance(json.loads(row[0]), list)
    finally:
        conn.close()


def test_init_db_is_idempotent(tmp_path):
    dataset = generate_dataset(seed=42, now=FIXED_NOW)
    db_path = tmp_path / "business.db"
    init_db(db_path, dataset)
    init_db(db_path, dataset)  # re-import replaces, does not duplicate
    conn = sqlite3.connect(db_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 200
    finally:
        conn.close()


def test_cli_main_generates_seeds_and_db(tmp_path):
    exit_code = main(["--seed", "7", "--out", str(tmp_path), "--init-db"])
    assert exit_code == 0
    assert (tmp_path / "orders.json").exists()
    assert (tmp_path / "business.db").exists()
    conn = sqlite3.connect(tmp_path / "business.db")
    try:
        assert conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 200
    finally:
        conn.close()
