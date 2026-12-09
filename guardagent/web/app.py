"""The Web approval console (SYSTEM-DESIGN §7.5).

A FastAPI app serving one dependency-free HTML page plus a small JSON API:

* ``GET  /``                              — the single page (5 s polling)
* ``GET  /api/approvals?status=pending``  — ticket list (kind + escalation_seq)
* ``GET  /api/approvals/{id}``            — ticket detail (+ escalation history)
* ``POST /api/approvals/{id}/decision``   — ``{decision, approver, note, info}``
* ``GET  /api/runs/{run_id}/events``      — the run's audit event stream

Every decision goes through the *same* :meth:`AgentRuntime.decide` entry point
the CLI uses — no second resolution path. Each list request also runs the
timeout sweep (§7.2: the demo has no resident sweeper process).

**No authentication** (R4): this console is for the local demo only, bound to
127.0.0.1 by default; the README says so explicitly.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from guardagent.approvals import escalation_history, sweep_timeouts
from guardagent.bootstrap import (
    DEFAULT_AUDIT_PATH,
    DEFAULT_BUSINESS_DB,
    DEFAULT_STATE_DB,
    GuardAgentStack,
    build_stack,
)
from guardagent.llm import LLMProvider
from guardagent.models import (
    APPROVAL_HUMAN_DECISIONS,
    ESCALATION_HUMAN_DECISIONS,
    ApprovalRequest,
    ApprovalStatus,
)

_DEFAULT_TIMEOUT_MINUTES = 30


class DecisionRequest(BaseModel):
    """The POST body of ``/api/approvals/{id}/decision``."""

    decision: str
    approver: str = ""
    note: str = ""
    info: str | None = None


def _parse_utc(value: str) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed


def create_app(
    *,
    state_db: str | Path = DEFAULT_STATE_DB,
    business_db: str | Path = DEFAULT_BUSINESS_DB,
    policy_path: str | Path | None = None,
    audit_path: str | Path = DEFAULT_AUDIT_PATH,
    llm: LLMProvider | None = None,
) -> FastAPI:
    """Build the approval console app around a persistent runtime stack."""
    stack: GuardAgentStack = build_stack(
        state_db=state_db,
        business_db=business_db,
        policy_path=policy_path,
        audit_path=audit_path,
        llm=llm,
    )
    timeout_minutes = float(stack.config.approval_timeout_minutes)
    app = FastAPI(title="guardagent approval console", version="0.3.0")
    app.state.stack = stack

    # -- helpers ---------------------------------------------------------------

    def _sweep() -> None:
        """Timeout sweep on request (§7.2): the demo has no background sweeper."""
        runtime = stack.runtime

        def resolver(run_id: str, payload: dict[str, Any]) -> None:
            runtime.resume(run_id, payload)

        sweep_timeouts(
            stack.store, timeout_minutes=timeout_minutes, resolver=resolver
        )

    def _ticket_json(ticket: ApprovalRequest, *, with_history: bool) -> dict[str, Any]:
        data: dict[str, Any] = ticket.model_dump(mode="json")
        requested = _parse_utc(ticket.requested_at)
        if requested is not None:
            now = datetime.now(tz=requested.tzinfo)
            if ticket.status is ApprovalStatus.PENDING:
                data["waiting_s"] = round((now - requested).total_seconds(), 1)
                data["timeout_at"] = (
                    requested + timedelta(minutes=timeout_minutes)
                ).isoformat()
            else:
                data["waiting_s"] = None
                data["timeout_at"] = None
        else:
            data["waiting_s"] = None
            data["timeout_at"] = None
        if with_history and ticket.kind == "escalation" and ticket.escalation_seq:
            data["history"] = escalation_history(
                stack.store, ticket.run_id, before_seq=ticket.escalation_seq
            )
        return data

    def _audit_events(run_id: str) -> list[dict[str, Any]]:
        path = Path(audit_path)
        if not path.exists():
            return []
        events = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            if entry.get("run_id") == run_id:
                events.append(entry)
        return events

    # -- routes ------------------------------------------------------------------

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return PAGE_HTML

    @app.get("/api/approvals")
    def list_approvals(status: str = "pending", run_id: str | None = None) -> JSONResponse:
        _sweep()
        if status == "all":
            tickets = stack.store.list(run_id=run_id)
        elif status == "pending":
            tickets = stack.store.list(status=ApprovalStatus.PENDING, run_id=run_id)
        else:
            try:
                tickets = stack.store.list(status=ApprovalStatus(status), run_id=run_id)
            except ValueError:
                return JSONResponse(
                    {"error": f"unknown status '{status}'"}, status_code=400
                )
        return JSONResponse({"items": [_ticket_json(t, with_history=False) for t in tickets]})

    @app.get("/api/approvals/{approval_id}")
    def get_approval(approval_id: str) -> JSONResponse:
        _sweep()
        ticket = stack.store.get(approval_id)
        if ticket is None:
            return JSONResponse({"error": f"ticket '{approval_id}' not found"}, status_code=404)
        return JSONResponse(_ticket_json(ticket, with_history=True))

    @app.post("/api/approvals/{approval_id}/decision")
    def decide(approval_id: str, body: DecisionRequest) -> JSONResponse:
        _sweep()
        ticket = stack.store.get(approval_id)
        if ticket is None:
            return JSONResponse({"error": f"ticket '{approval_id}' not found"}, status_code=404)
        if ticket.status is not ApprovalStatus.PENDING:
            return JSONResponse(
                {"error": f"ticket '{approval_id}' is already resolved ({ticket.status})"},
                status_code=409,
            )

        # Decisions are validated against the ticket kind (§7.5): a human may
        # never drive the wrong state machine.
        allowed = (
            APPROVAL_HUMAN_DECISIONS if ticket.kind == "approval" else ESCALATION_HUMAN_DECISIONS
        )
        if body.decision not in allowed:
            return JSONResponse(
                {
                    "error": (
                        f"decision '{body.decision}' is not valid for a '{ticket.kind}' ticket "
                        f"(allowed: {', '.join(sorted(allowed))})"
                    )
                },
                status_code=400,
            )
        if not body.approver.strip():
            return JSONResponse({"error": "approver is required"}, status_code=400)
        if ticket.kind == "approval" and body.decision == "reject" and not body.note.strip():
            return JSONResponse({"error": "rejecting an approval requires a note"}, status_code=400)
        if (
            ticket.kind == "escalation"
            and body.decision == "reply"
            and not (body.info or "").strip()
        ):
            return JSONResponse(
                {"error": "replying to an escalation requires info (the information sent back)"},
                status_code=400,
            )

        try:
            state = stack.runtime.decide(
                approval_id,
                decision=body.decision,
                approver=body.approver.strip(),
                note=body.note,
                info=body.info,
            )
        except KeyError:
            return JSONResponse({"error": f"ticket '{approval_id}' not found"}, status_code=404)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)

        interrupted = "__interrupt__" in state
        return JSONResponse(
            {
                "ok": True,
                "interrupted": interrupted,
                "outcome": state.get("outcome"),
                "final": state.get("final"),
                "next_ticket": state["__interrupt__"][0].value.get("approval_id")
                if interrupted
                else None,
            }
        )

    @app.get("/api/runs/{run_id}/events")
    def run_events(run_id: str) -> JSONResponse:
        events = _audit_events(run_id)
        if not events:
            path = Path(audit_path)
            if not path.exists():
                return JSONResponse(
                    {"error": f"no audit file at {path}"}, status_code=404
                )
        return JSONResponse({"run_id": run_id, "events": events})

    return app


def main(argv: list[str] | None = None) -> int:
    """``guardagent-web`` entry point (default 127.0.0.1:8377, no auth — R4)."""
    import uvicorn

    parser = argparse.ArgumentParser(prog="guardagent-web", description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8377)
    parser.add_argument("--state-db", default=DEFAULT_STATE_DB)
    parser.add_argument("--business-db", default=DEFAULT_BUSINESS_DB)
    parser.add_argument("--policy", default=None)
    parser.add_argument("--audit", default=DEFAULT_AUDIT_PATH)
    args = parser.parse_args(argv)

    app = create_app(
        state_db=args.state_db,
        business_db=args.business_db,
        policy_path=args.policy,
        audit_path=args.audit,
    )
    print(
        f"guardagent approval console on http://{args.host}:{args.port} "
        "(local demo only — no authentication)",
        flush=True,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


# -- the single page ---------------------------------------------------------------

PAGE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>guardagent — approval console</title>
<style>
  :root { --approval: #b45309; --escalation: #1d4ed8; --bg: #f6f7f9; }
  * { box-sizing: border-box; }
  body { font-family: ui-sans-serif, system-ui, sans-serif; margin: 0;
         background: var(--bg); color: #111; }
  header { background: #111827; color: #fff; padding: 14px 22px; display: flex;
           gap: 16px; align-items: center; }
  header h1 { font-size: 17px; margin: 0; }
  header .sub { color: #9ca3af; font-size: 12px; }
  header label { font-size: 13px; margin-left: auto; }
  header input { padding: 6px 8px; border-radius: 6px; border: 1px solid #374151;
                 background: #1f2937; color: #fff; }
  main { max-width: 980px; margin: 22px auto; padding: 0 16px; }
  .card { background: #fff; border: 1px solid #e5e7eb; border-radius: 10px;
          margin-bottom: 14px; overflow: hidden; }
  .card.approval { border-left: 6px solid var(--approval); }
  .card.escalation { border-left: 6px solid var(--escalation); }
  .card-head { padding: 12px 16px; cursor: pointer; }
  .badge { display: inline-block; font-size: 11px; font-weight: 700; letter-spacing: .4px;
           padding: 2px 8px; border-radius: 999px; color: #fff; margin-right: 8px; }
  .badge.approval { background: var(--approval); }
  .badge.escalation { background: var(--escalation); }
  .meta { color: #6b7280; font-size: 12px; margin-top: 4px; }
  .countdown { font-variant-numeric: tabular-nums; font-weight: 600; }
  .countdown.urgent { color: #b91c1c; }
  .detail { display: none; border-top: 1px solid #e5e7eb; padding: 14px 16px; background: #fafafa; }
  .card.open .detail { display: block; }
  pre.args { background: #111827; color: #d1d5db; padding: 10px; border-radius: 8px;
             font-size: 12px; overflow-x: auto; }
  .reasoning { font-size: 13px; color: #374151; margin: 8px 0; }
  .history { font-size: 12px; color: #374151; background: #eef2ff; border: 1px solid #c7d2fe;
             border-radius: 8px; padding: 8px 10px; margin: 8px 0; }
  .actions { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; align-items: center; }
  button { border: 0; border-radius: 8px; padding: 8px 14px; font-size: 13px; font-weight: 600;
           cursor: pointer; color: #fff; }
  button:disabled { opacity: .5; cursor: default; }
  button.approve { background: #047857; }
  button.reject { background: #b91c1c; }
  button.reply { background: var(--escalation); }
  button.takeover { background: #7c3aed; }
  textarea, input.note { width: 100%; padding: 8px; border: 1px solid #d1d5db; border-radius: 8px;
                         font: inherit; font-size: 13px; }
  .disclaimer { font-size: 12px; color: #92400e; background: #fffbeb; border: 1px solid #fde68a;
                border-radius: 8px; padding: 8px 10px; margin: 8px 0; }
  .empty { color: #6b7280; padding: 30px; text-align: center; }
  .err { color: #b91c1c; font-size: 12px; margin-top: 6px; }
</style>
</head>
<body>
<header>
  <div>
    <h1>guardagent — approval console</h1>
    <div class="sub">local demo only · no authentication · synthetic data · polls every 5 s</div>
  </div>
  <label>Operator name
    <input id="approver" placeholder="your name" value="">
  </label>
</header>
<main>
  <div id="list"><div class="empty">Loading…</div></div>
</main>
<script>
const $ = (sel, el) => (el || document).querySelector(sel);

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => (
    {"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
}

function fmtWait(sec) {
  if (sec == null) return "";
  const s = Math.max(0, Math.round(sec));
  if (s < 60) return s + "s";
  if (s < 3600) return Math.floor(s / 60) + "m " + (s % 60) + "s";
  return Math.floor(s / 3600) + "h " + Math.floor((s % 3600) / 60) + "m";
}

function countdownLeft(item) {
  if (!item.timeout_at) return null;
  return (new Date(item.timeout_at) - Date.now()) / 1000;
}

function historyHtml(item) {
  if (!item.history || !item.history.length) return "";
  const rows = item.history.map(h =>
    `<div>#${h.escalation_seq} — ${esc(h.reason || "(no reason)")} → ${esc(h.status)}` +
    (h.info_summary ? ` — human reply: “${esc(h.info_summary)}”` : "") + `</div>`).join("");
  return `<div class="history"><strong>Prior escalations of this run</strong> (the agent keeps
    coming back — decide whether to continue):${rows}</div>`;
}

function actionsHtml(item) {
  const kind = item.kind;
  if (kind === "approval") {
    return `
      <div class="actions">
        <button class="approve" onclick="decide('${item.id}','approve')">Approve</button>
        <button class="reject" onclick="decide('${item.id}','reject')">Reject</button>
        <input class="note" id="note-${item.id}"
               placeholder="note (required to reject)" style="max-width:340px">
      </div>
      <div class="err" id="err-${item.id}"></div>`;
  }
  return `
    <div class="disclaimer">⚠ Supplementary information does <strong>not</strong> constitute
      permission. Replying returns the task to the agent with your information as an
      observation; any irreversible action still requires its own approval ticket.</div>
    <textarea id="info-${item.id}" rows="3"
      placeholder="Information to send back to the agent (required for reply)…"></textarea>
    <div class="actions">
      <button class="reply" onclick="decide('${item.id}','reply')">Reply &amp; return</button>
      <button class="takeover" onclick="decide('${item.id}','take_over')">Take over</button>
      <button class="reject" onclick="decide('${item.id}','reject')">Terminate</button>
    </div>
    <div class="err" id="err-${item.id}"></div>`;
}

function cardHtml(item) {
  const seq = item.escalation_seq ? ` — escalation #${item.escalation_seq} of this run` : "";
  const left = countdownLeft(item);
  const urgent = left != null && left < 300 ? " urgent" : "";
  const cd = left != null ? ` · auto-${item.kind === "approval" ? "reject" : "handoff"} in
      <span class="countdown${urgent}" data-deadline="${item.timeout_at}">
        ${fmtWait(left)}</span>` : "";
  return `
  <div class="card ${item.kind}${openIds.has(item.id) ? " open" : ""}" id="card-${item.id}">
    <div class="card-head" onclick="toggle('${item.id}')">
      <span class="badge ${item.kind}">
        ${item.kind === "approval" ? "APPROVAL" : "ESCALATION"}</span>
      <strong>${esc(item.tool)}</strong>${seq}
      <div class="meta">ticket ${esc(item.id)} · run ${esc(item.run_id)} ·
        waiting ${fmtWait(item.waiting_s)}${cd} · click to expand</div>
    </div>
    <div class="detail">
      <div class="reasoning"><strong>LLM reasoning:</strong>
        ${esc(item.reasoning || "(none)")}</div>
      <pre class="args">${esc(JSON.stringify(item.args, null, 2))}</pre>
      ${historyHtml(item)}
      ${actionsHtml(item)}
    </div>
  </div>`;
}

const openIds = new Set();

function toggle(id) {
  openIds.has(id) ? openIds.delete(id) : openIds.add(id);
  $("#card-" + id).classList.toggle("open");
}

async function decide(id, decision) {
  const approver = $("#approver").value.trim();
  const errEl = $("#err-" + id);
  errEl.textContent = "";
  if (!approver) { errEl.textContent = "Enter your name (operator) first."; return; }
  const body = { decision, approver };
  if (decision === "reject") {
    const note = ($("#note-" + id) || {}).value || "";
    if (!note.trim()) { errEl.textContent = "A note is required to reject."; return; }
    body.note = note;
  }
  if (decision === "reply") {
    const info = ($("#info-" + id) || {}).value || "";
    if (!info.trim()) {
      errEl.textContent = "Reply requires the information to send back."; return;
    }
    body.info = info;
  }
  const res = await fetch(`/api/approvals/${encodeURIComponent(id)}/decision`, {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) { errEl.textContent = data.error || ("HTTP " + res.status); return; }
  openIds.delete(id);
  refresh();
}

async function refresh() {
  let items;
  try {
    const res = await fetch("/api/approvals?status=pending");
    const data = await res.json();
    items = data.items || [];
  } catch (e) { return; }
  const list = $("#list");
  if (!items.length) {
    list.innerHTML = '<div class="empty">No pending approvals or escalations. 🎉</div>';
    return;
  }
  list.innerHTML = items.map(cardHtml).join("");
}

refresh();
setInterval(refresh, 5000);
</script>
</body>
</html>
"""
