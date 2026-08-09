"""Local review queue (plan §3.5).

One page, keyboard-only: A accept, E edit, R reject. Decisions are written back
to the JSONL with a reviewer and timestamp, so a reviewed eval set carries its
own audit trail.

Deliberately plain. The review queue is a tool for one person to clear a few
dozen flagged items quickly, and anything more elaborate would be time not spent
on the experiments.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..models import TaskRecord, dump_jsonl, load_jsonl

PENDING = "pending"


def pending_items(records: list[TaskRecord]) -> list[TaskRecord]:
    return [r for r in records if r.review == PENDING]


def apply_decision(
    record: TaskRecord,
    decision: str,
    reviewer: str,
    nl_task: str | None = None,
    gt_args: dict[str, Any] | None = None,
    now: str | None = None,
) -> TaskRecord:
    """Record a review decision on a task.

    An edit is stored as ``edited`` rather than ``accepted`` so the reported flag
    rate can distinguish "the generator was right" from "a human fixed it".
    """
    if decision not in ("accept", "edit", "reject"):
        raise ValueError(f"unknown decision {decision!r}")

    if decision == "edit":
        if nl_task is not None:
            record.nl_task = nl_task
        if gt_args is not None:
            record.gt_args = gt_args
        record.review = "edited"
    elif decision == "accept":
        record.review = "accepted"
    else:
        record.review = "rejected"

    record.provenance.models["reviewer"] = reviewer
    record.provenance.models["reviewed_at"] = now or datetime.now(UTC).isoformat()
    return record


def review_stats(records: list[TaskRecord]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for r in records:
        counts[r.review] = counts.get(r.review, 0) + 1
    return counts


PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>mcpopt review</title>
<style>
body {{ font: 15px/1.6 ui-monospace, Menlo, monospace; max-width: 50rem;
       margin: 3rem auto; padding: 0 1.5rem; }}
.task {{ font-size: 1.3rem; margin: 1.5rem 0; }}
.meta {{ color: #666; font-size: 0.85rem; }}
textarea {{ width: 100%; font: inherit; }}
kbd {{ background: #eee; padding: 0 .35rem; border-radius: 3px; }}
.done {{ color: #060; }}
</style></head><body>
<p class="meta">{position} of {total} flagged &middot; rule {rule} &middot; tier {tier}</p>
<p class="task">{nl_task}</p>
<p class="meta">ground truth: <code>{gt_tool}({gt_args})</code></p>
<form method="post" action="/decide">
  <input type="hidden" name="task_id" value="{task_id}">
  <textarea name="nl_task" rows="3">{nl_task}</textarea>
  <textarea name="gt_args" rows="2">{gt_args}</textarea>
  <p>
    <button name="decision" value="accept">A accept</button>
    <button name="decision" value="edit">E edit</button>
    <button name="decision" value="reject">R reject</button>
  </p>
</form>
<p class="meta">Keys: <kbd>a</kbd> accept, <kbd>e</kbd> edit, <kbd>r</kbd> reject</p>
<script>
document.addEventListener('keydown', e => {{
  if (e.target.tagName === 'TEXTAREA') return;
  const map = {{a: 'accept', e: 'edit', r: 'reject'}};
  const v = map[e.key.toLowerCase()];
  if (v) document.querySelector(`button[value="${{v}}"]`).click();
}});
</script>
</body></html>"""

DONE_PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>done</title></head>
<body style="font: 15px/1.6 ui-monospace, Menlo, monospace; max-width: 50rem; margin: 3rem auto;">
<p class="done">Queue clear. {stats}</p></body></html>"""


def render(record: TaskRecord | None, position: int, total: int, stats: dict[str, int]) -> str:
    if record is None:
        return DONE_PAGE.format(stats=json.dumps(stats))
    return PAGE.format(
        position=position,
        total=total,
        rule=record.provenance.routing_rule or "-",
        tier=record.arg_tier,
        nl_task=record.nl_task,
        gt_tool=record.gt_tool or "refuse",
        gt_args=json.dumps(record.gt_args),
        task_id=record.id,
    )


def build_app(path: str | Path, reviewer: str = "local"):
    """FastAPI app over one JSONL file. Every decision is persisted immediately."""
    from fastapi import FastAPI, Form
    from fastapi.responses import HTMLResponse, RedirectResponse

    path = Path(path)
    app = FastAPI(title="mcpopt review")

    def _load() -> list[TaskRecord]:
        return load_jsonl(str(path))

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        records = _load()
        queue = pending_items(records)
        total = len(queue)
        record = queue[0] if queue else None
        done = len(records) - total
        return render(record, done + 1, len(records), review_stats(records))

    @app.post("/decide")
    def decide(
        task_id: str = Form(...),
        decision: str = Form(...),
        nl_task: str = Form(""),
        gt_args: str = Form("{}"),
    ) -> RedirectResponse:
        records = _load()
        for r in records:
            if r.id == task_id:
                try:
                    parsed_args = json.loads(gt_args)
                except json.JSONDecodeError:
                    parsed_args = None
                apply_decision(r, decision, reviewer, nl_task or None, parsed_args)
                break
        dump_jsonl(records, str(path))
        return RedirectResponse("/", status_code=303)

    return app


def serve(
    path: str | Path,
    host: str = "127.0.0.1",
    port: int = 8765,
    reviewer: str = "local",
) -> None:  # pragma: no cover
    import uvicorn

    uvicorn.run(build_app(path, reviewer=reviewer), host=host, port=port, log_level="warning")
