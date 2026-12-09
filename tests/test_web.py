"""Web approval console tests (SYSTEM-DESIGN §7.5).

Every endpoint is exercised through FastAPI's TestClient (no network): the
single page, the ticket list/detail, the decision endpoint (including the
per-kind decision validation and the 4xx contract) and the run-events stream.
Decisions go through ``AgentRuntime.decide`` — the same entry point the CLI
uses — asserted by the completed/refunded outcomes below.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from guardagent.llm.scripted import ScriptedLLM, ScriptedStep
from guardagent.services import MockBusinessService
from guardagent.web.app import create_app

REFUND_TASK = "Refund ORD-9001 ($499.99), the customer changed their mind."
ESCALATE_TASK = "Customer says the address is wrong, help me handle it."

REFUND_SCRIPT = [
    {
        "response": {"action": {"tool": "execute_refund",
                                "args": {"order_id": "ORD-9001", "amount": 499.99},
                                "reasoning": "Customer asked for a refund; order is delivered."}},
        "after": REFUND_TASK,
    },
    {"response": {"final": "Refund executed."}, "after": "refunded"},
]
ESCALATE_SCRIPT = [
    {
        "response": {"action": {"tool": "escalate_to_human", "args": {"reason": "no order id"}}},
        "after": ESCALATE_TASK,
    },
    {"response": {"final": "Handled."}, "after": "human_operator"},
]


@pytest.fixture
def make_client(tmp_path, business_db, audit_path):
    """Build a console app (with a scripted LLM) and a TestClient for it."""
    state_db = tmp_path / "state.db"

    def _make(script_steps):
        llm = ScriptedLLM([ScriptedStep(**step) for step in script_steps])
        app = create_app(
            state_db=state_db,
            business_db=business_db,
            audit_path=audit_path,
            llm=llm,
        )
        return app, TestClient(app)

    return _make


def _pause(app, task: str, run_id: str) -> dict:
    """Run a task through the app's runtime until it interrupts."""
    state = app.state.stack.runtime.run(task, run_id=run_id)
    assert "__interrupt__" in state
    return state["__interrupt__"][0].value


def _backdate(store, ticket_id: str) -> None:
    old = (datetime.now(UTC) - timedelta(hours=5)).isoformat()
    with store._lock:  # white-box: the test needs a past timestamp
        store._conn.execute(
            "UPDATE approvals SET requested_at = ? WHERE id = ?", (old, ticket_id)
        )
        store._conn.commit()


class TestIndexPage:
    def test_single_page_contains_the_required_ui(self, make_client):
        app, client = make_client(REFUND_SCRIPT)
        html = client.get("/").text
        assert client.get("/").status_code == 200
        # Color-coded kinds (approval amber vs escalation blue).
        assert ".badge.approval" in html and ".badge.escalation" in html
        assert "APPROVAL" in html and "ESCALATION" in html
        # The three explicit escalation buttons.
        assert "Reply &amp; return" in html
        assert "Take over" in html
        assert "Terminate" in html
        # Invariant 6 made explicit in the UI copy.
        assert "does <strong>not</strong> constitute" in html
        assert "permission" in html
        # 5 s polling + the decision API shape.
        assert "setInterval(refresh, 5000)" in html
        assert "/api/approvals" in html
        assert "approver" in html.lower()


class TestApprovalEndpoints:
    def test_list_and_detail_and_decision_flow(self, make_client, business_db):
        app, client = make_client(REFUND_SCRIPT)
        payload = _pause(app, REFUND_TASK, "r-web1")

        listing = client.get("/api/approvals?status=pending").json()
        assert len(listing["items"]) == 1
        item = listing["items"][0]
        assert item["id"] == payload["approval_id"]
        assert item["kind"] == "approval"
        assert item["waiting_s"] is not None and item["timeout_at"] is not None

        detail = client.get(f"/api/approvals/{payload['approval_id']}").json()
        assert detail["args"] == {"order_id": "ORD-9001", "amount": 499.99}
        assert detail["reasoning"]  # full args + reasoning available on expand

        res = client.post(
            f"/api/approvals/{payload['approval_id']}/decision",
            json={"decision": "approve", "approver": "jack"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["ok"] and body["outcome"] == "completed"

        services = MockBusinessService(business_db)
        try:
            assert services.get_order("ORD-9001")["status"] == "refunded"
        finally:
            services.close()

    def test_list_status_filters_and_bad_status(self, make_client):
        app, client = make_client(REFUND_SCRIPT)
        assert client.get("/api/approvals?status=pending").json()["items"] == []
        assert client.get("/api/approvals?status=bogus").status_code == 400

    def test_detail_unknown_ticket_404(self, make_client):
        _, client = make_client(REFUND_SCRIPT)
        assert client.get("/api/approvals/nope").status_code == 404

    def test_decision_unknown_ticket_404(self, make_client):
        _, client = make_client(REFUND_SCRIPT)
        res = client.post(
            "/api/approvals/nope/decision",
            json={"decision": "approve", "approver": "jack"},
        )
        assert res.status_code == 404

    def test_approve_needs_approver(self, make_client):
        app, client = make_client(REFUND_SCRIPT)
        payload = _pause(app, REFUND_TASK, "r-web2")
        res = client.post(
            f"/api/approvals/{payload['approval_id']}/decision",
            json={"decision": "approve", "approver": "  "},
        )
        assert res.status_code == 400

    def test_reject_needs_note(self, make_client):
        app, client = make_client(REFUND_SCRIPT)
        payload = _pause(app, REFUND_TASK, "r-web3")
        res = client.post(
            f"/api/approvals/{payload['approval_id']}/decision",
            json={"decision": "reject", "approver": "jack"},
        )
        assert res.status_code == 400
        res = client.post(
            f"/api/approvals/{payload['approval_id']}/decision",
            json={"decision": "reject", "approver": "jack", "note": "suspicious"},
        )
        assert res.status_code == 200
        assert res.json()["outcome"] == "rejected"

    def test_double_decision_conflicts(self, make_client):
        app, client = make_client(REFUND_SCRIPT)
        payload = _pause(app, REFUND_TASK, "r-web4")
        url = f"/api/approvals/{payload['approval_id']}/decision"
        assert client.post(url, json={"decision": "approve", "approver": "jack"}).status_code == 200
        again = client.post(url, json={"decision": "reject", "approver": "kim", "note": "x"})
        assert again.status_code == 409


class TestEscalationEndpoints:
    def test_escalation_detail_carries_kind_seq_and_history(self, make_client):
        app, client = make_client(ESCALATE_SCRIPT)
        payload = _pause(app, ESCALATE_TASK, "r-web5")
        detail = client.get(f"/api/approvals/{payload['approval_id']}").json()
        assert detail["kind"] == "escalation"
        assert detail["escalation_seq"] == 1
        assert detail["history"] == []  # first escalation of the run

    def test_decision_validated_against_kind(self, make_client):
        app, client = make_client(ESCALATE_SCRIPT)
        payload = _pause(app, ESCALATE_TASK, "r-web6")
        # "approve" is an approval decision — an escalation ticket must refuse it.
        res = client.post(
            f"/api/approvals/{payload['approval_id']}/decision",
            json={"decision": "approve", "approver": "jack"},
        )
        assert res.status_code == 400
        assert "not valid" in res.json()["error"]

    def test_reply_requires_info(self, make_client):
        app, client = make_client(ESCALATE_SCRIPT)
        payload = _pause(app, ESCALATE_TASK, "r-web7")
        url = f"/api/approvals/{payload['approval_id']}/decision"
        res = client.post(url, json={"decision": "reply", "approver": "jack"})
        assert res.status_code == 400
        res = client.post(url, json={"decision": "reply", "approver": "jack", "info": "  "})
        assert res.status_code == 400
        res = client.post(
            url, json={"decision": "reply", "approver": "jack", "info": "The order is ORD-9001."}
        )
        assert res.status_code == 200
        assert res.json()["outcome"] == "completed"

    def test_take_over_is_terminal(self, make_client):
        app, client = make_client(ESCALATE_SCRIPT)
        payload = _pause(app, ESCALATE_TASK, "r-web8")
        res = client.post(
            f"/api/approvals/{payload['approval_id']}/decision",
            json={"decision": "take_over", "approver": "jack"},
        )
        assert res.status_code == 200 and res.json()["outcome"] == "handed_off"

    def test_terminate_is_terminal(self, make_client):
        app, client = make_client(ESCALATE_SCRIPT)
        payload = _pause(app, ESCALATE_TASK, "r-web9")
        res = client.post(
            f"/api/approvals/{payload['approval_id']}/decision",
            json={"decision": "reject", "approver": "jack"},
        )
        assert res.status_code == 200 and res.json()["outcome"] == "handed_off"


class TestRunEventsAndSweep:
    def test_run_events_stream(self, make_client):
        app, client = make_client(REFUND_SCRIPT)
        _pause(app, REFUND_TASK, "r-web10")
        body = client.get("/api/runs/r-web10/events").json()
        events = [e["event"] for e in body["events"]]
        assert events[0] == "task_start"
        assert "approval_requested" in events
        assert body["run_id"] == "r-web10"

    def test_run_events_unknown_run_404(self, make_client):
        _, client = make_client(REFUND_SCRIPT)
        assert client.get("/api/runs/no-such-run/events").status_code == 404

    def test_list_request_sweeps_timeouts(self, make_client):
        app, client = make_client(REFUND_SCRIPT)
        payload = _pause(app, REFUND_TASK, "r-web11")
        _backdate(app.state.stack.store, payload["approval_id"])

        # No resident sweeper: the list request itself performs the sweep (§7.2).
        listing = client.get("/api/approvals?status=pending").json()
        assert listing["items"] == []
        detail = client.get(f"/api/approvals/{payload['approval_id']}").json()
        assert detail["status"] == "timed_out"
        # The interrupted thread was resumed to its terminal state.
        end = [e for e in client.get("/api/runs/r-web11/events").json()["events"]
               if e["event"] == "task_end"]
        assert end and end[0]["outcome"] == "rejected"
