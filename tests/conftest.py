"""Shared fixtures: a seeded synthetic dataset in a temp database, plus the
wired components (config + registry + services + policy engine).

Tests never touch the repo's ``data/`` directory: every database is built in
pytest's ``tmp_path`` from a fixed seed, so the suite is hermetic and
reproducible.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from guardagent.config import PolicyConfig, load_policy
from guardagent.datagen import generate_dataset, init_db
from guardagent.policy import PolicyEngine
from guardagent.registry import ToolRegistry, build_registry
from guardagent.services import MockBusinessService

POLICY_PATH = Path(__file__).resolve().parent.parent / "policy.yaml"

TEST_SEED = 42


@pytest.fixture(scope="session")
def config() -> PolicyConfig:
    return load_policy(POLICY_PATH)


@pytest.fixture(scope="session")
def registry(config) -> ToolRegistry:
    return build_registry(config)


@pytest.fixture(scope="session")
def dataset():
    """The seeded dataset shared by all tests (built once per session)."""
    return generate_dataset(seed=TEST_SEED, now=date.today())


@pytest.fixture
def business_db(tmp_path, dataset):
    """A fresh business.db per test, so writes never leak between tests."""
    db_path = tmp_path / "business.db"
    init_db(db_path, dataset)
    return db_path


@pytest.fixture
def services(business_db):
    service = MockBusinessService(business_db)
    yield service
    service.close()


@pytest.fixture
def engine(config, registry, services) -> PolicyEngine:
    return PolicyEngine(config, registry, services, today=date.today())


@pytest.fixture
def audit_path(tmp_path):
    """A fresh audit JSONL file per test."""
    return tmp_path / "audit.jsonl"


@pytest.fixture
def runtime_factory(config, engine, services, audit_path):
    """Build AgentRuntime instances bound to the per-test services + audit file."""
    from guardagent.runtime import AgentRuntime

    def _make(llm, **kwargs):
        return AgentRuntime(
            config=config,
            engine=engine,
            services=services,
            llm=llm,
            audit_path=audit_path,
            today=date.today(),
            **kwargs,
        )

    return _make
