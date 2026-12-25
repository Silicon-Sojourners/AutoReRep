"""Read-side projections of the run journal and optional local sidecars."""

import logging
from threading import Lock

from fastapi import HTTPException

from .local import read_json
from .planning import ResearchInput

logger = logging.getLogger(__name__)


def autonomous(run):
    return (run.get("lab") or {}).get("kind") == "autonomous"


def display(run):
    if autonomous(run):
        from .openlab.repo_views import visible

        return visible(run)
    return run


SUMMARY_KEYS = (
    *ResearchInput.model_fields,
    "id",
    "created_at",
    "updated_at",
    "stage",
    "status",
    "model",
    "round",
    "summary",
    "research",
    "finished_at",
    "brief",
    "budget",
    "selection",
    "engine_version",
)
SCORE_KEYS = ("validity", "direction", "level", "n", "metric", "scores")


def _scores(audit, *extra):
    return {k: audit.get(k) for k in (*SCORE_KEYS, *extra)}


def summary(run):
    """Whitelist fields exposed by the run list for each stored format."""
    item = {k: run.get(k) for k in SUMMARY_KEYS}
    lab = run.get("lab") or {}
    kind = lab.get("kind")
    item.update(
        archived=run.get("archived", False),
        lab_kind=kind,
        executive_summary=run.get("executive_summary", {}),
    )
    if autonomous(run):
        from .openlab.findings import performance
        from .openlab.project_result import project_result
        from .openlab.repo_views import benchmark_summary, display_summary

        item["project_result"] = project_result(run)
        if run.get("study_results"):
            item["registered"] = True
        if protocol := run.get("source_protocol"):
            item["source_protocol"] = {
                "status": protocol.get("status"),
                "coverage": protocol.get("coverage"),
                "inputs": {
                    "rows": {
                        "fit": protocol.get("inputs", {}).get("rows", {}).get("fit")
                    }
                },
                "constraints": {
                    k: v
                    for k, v in protocol.get("constraints", {}).items()
                    if k == "shots"
                },
            }
        item["performance"] = performance(run)
        item["executive_summary"] = display_summary(run)
        if run.get("benchmark"):
            item["benchmark"] = benchmark_summary(run)
    if run.get("presentation"):
        item["presentation"] = run["presentation"]

    target = (lab.get("target") or {}).get("audit")
    item["holdout"] = None
    if target:
        item["holdout"] = {**_scores(target), "reviewed": bool(lab.get("review_note"))}
    if kind == "taskbench":
        item.update(task_id=lab.get("task_id"), profile=lab.get("profile"))
        last = next(
            (
                t
                for t in reversed(lab.get("trials", []))
                if (t.get("audit") or {}).get("scores")
            ),
            None,
        )
        if last:
            item["diagnosis"] = {
                "id": last["id"],
                **_scores(last["audit"], "goal_progress"),
            }
        if target:
            item["holdout"]["goal_progress"] = target.get("goal_progress")
    elif kind == "pretrained":
        last_audit = (lab.get("trials") or [{}])[-1].get("audit")
        if last_audit:
            item["diagnosis"] = _scores(last_audit, "top1")
        if target:
            item["holdout"]["top1"] = target.get("top1")
    return item


def stored_run(rid, ws, *, read_only=False):
    """Return the editable journal alone. Never persist local presentation fields."""
    try:
        return ws.load(rid) if read_only else ws.load_journal(rid)
    except FileNotFoundError:
        raise HTTPException(404, "未找到研究记录。") from None
    except (ValueError, OSError):
        raise HTTPException(409, "研究日志无法读取，已保留原文件。") from None


def _revision(path):
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    return info.st_ino, info.st_mtime_ns, info.st_size


class RunIndex:
    """Cache only public, stable summary rows. Decisions always read the original journal."""

    def __init__(self, ws):
        self.ws = ws
        self._rows = {}
        self._lock = Lock()

    def list(self):
        rows, cache = [], {}
        with self._lock:
            for path in self.ws.runs.glob("*/run.json"):
                rid = path.parent.name
                try:
                    revision = (
                        _revision(path),
                        _revision(path.with_name("family_review.json")),
                    )
                    if revision[0] is None:
                        continue
                    previous = self._rows.get(rid)
                    if previous and previous[0] == revision:
                        cache[rid] = previous
                        rows.append(previous[1])
                        continue
                    run = self.ws.load_journal(rid)
                    item = summary(project_view(run, self.ws, rid))
                    # Other formats depend on live branch membership and presentation files.
                    if autonomous(run) and run["status"] == "completed":
                        cache[rid] = revision, item
                    rows.append(item)
                except FileNotFoundError:
                    continue
                except (ValueError, OSError, TypeError, KeyError):
                    logger.warning("Unable to display journal %s", rid)
            self._rows = cache
        return sorted(rows, key=lambda row: row.get("created_at") or "", reverse=True)


def project_view(record, ws, rid):
    """Enrich one freshly loaded record in place for display."""
    if autonomous(record):
        review = ws.folder(rid) / "family_review.json"
        if review.is_file():
            record["family_review"] = read_json(review)
        return record
    if record.get("engine") != "openlab":
        return record
    from .openlab.continuity import describe

    folder = ws.folder(rid)
    note = folder / "reassessment.json"
    if note.exists():
        record["lab"]["review_note"] = read_json(note)["note"]
    caption = folder / "presentation.json"
    if caption.exists():
        record["presentation"] = {
            k: v
            for k, v in read_json(caption).items()
            if k in ("title", "scope", "note", "caveat") and isinstance(v, str)
        }
    describe(ws, record)
    return record


def load_run(rid, ws):
    return project_view(stored_run(rid, ws, read_only=True), ws, rid)
