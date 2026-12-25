"""Record the scope of each result and link independent branches without rewriting their parents."""

from shutil import copy2
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..local import read_json, save_json, timestamp
from ..planning import ResearchInput
from . import project, taskmetrics


class Request(BaseModel):
    research_mode: Literal["quick", "autonomous", "guided"] = "autonomous"
    rounds: int = Field(default=3, ge=1, le=32)
    max_minutes: int | None = Field(default=None, ge=1, le=1440)
    gpu: bool = False
    profile: str = Field(default="default", pattern="^[a-zA-Z0-9_-]{1,60}$")
    goal: str = Field(default="", max_length=4000)
    question: str = Field(default="", max_length=4000)


def empty(parent=None):
    return dict(
        parent_id=parent,
        children=[],
        effect="unresolved",
        mechanism="unresolved",
        next_question="",
        history=[],
        can_continue=True,
    )


def result(t):
    a = t.get("audit") or {}
    if a.get("validity") != "V":
        return "unresolved"
    if a.get("direction") == -1:
        return "limited"
    if a.get("direction") == 1:
        return (
            "supported"
            if a.get("level") == "A" and t.get("id") == "T1"
            else "exploratory"
        )
    return "unresolved"


def record(r, t):
    state = r.setdefault("research", empty())
    q = t.get("inquiry") or {}
    probe = (t.get("task_study") or {}).get("prediction_test", {})
    mechanism = probe.get("state") or {
        "consistent": "exploratory",
        "contradicted": "contradicted",
    }.get(q.get("verdict"), "unresolved")
    why = probe.get("summary") or {
        "exploratory": "拟合区观测符合预言，尚待区分其他解释。",
        "contradicted": "拟合区反证与预言相悖。",
    }.get(mechanism, "尚无可独立区分竞争解释的观测。")
    effect = result(t)
    entry = dict(
        trial=t["id"],
        effect=effect,
        mechanism=mechanism,
        reason=why,
        question=t.get("next_question", ""),
        parents=[t["from"]]
        if t.get("from")
        else next(
            (
                h.get("parents", [])
                for h in q.get("hypotheses", [])
                if h.get("id") == q.get("active_hypothesis")
            ),
            t.get("parents", []),
        ),
    )
    state["history"] = [e for e in state["history"] if e["trial"] != t["id"]] + [entry]
    state.update(effect=effect, mechanism=mechanism, next_question=entry["question"])
    t.update(mechanism=mechanism, effect=effect)
    for h in q.get("hypotheses", []):
        if h.get("id") == q.get("active_hypothesis"):
            h.update(status=mechanism, effect=effect, observation=why)


def describe(ws, r):
    if r.get("engine") != "openlab":
        return
    lab = r.get("lab") or {}
    default = next(
        (m["goal"] for m in taskmetrics.catalog() if m["id"] == lab.get("task_id")),
        None,
    )
    if lab.get("kind") == "taskbench" and default == r.get("question"):
        for t in [*lab.get("trials", []), lab.get("target")]:
            if t and (a := t.get("audit")):
                a["goal_progress"] = taskmetrics.goal_progress(
                    lab["task_id"], a.get("by_arm")
                )
    if "research" not in r:
        r["research"] = empty()
        for t in [*lab.get("trials", []), lab.get("target")]:
            if t and t.get("audit"):
                record(
                    r,
                    dict(
                        t,
                        inquiry={
                            k: v
                            for k, v in (t.get("inquiry") or {}).items()
                            if k != "hypotheses"
                        },
                    ),
                )
    s = r["research"]
    s["can_continue"] = r.get("status") in ("completed", "paused", "failed") and bool(
        lab.get("trials")
    )
    if "id" not in r:
        return
    children = ws.home / "branches" / r.get("id", "missing")
    s["children"] = [
        c
        for p in sorted(children.glob("*.json"))
        if (ws.runs / (c := read_json(p))["id"] / "run.json").is_file()
    ]


def branch(ws, kb, parent, req):
    from .taskstudy import make_task
    from .workflow import begin

    if not parent.get("research", {}).get("can_continue"):
        raise ValueError("请先暂停或完成至少一次实验。")
    rid = parent["id"]
    q = (
        req.question.strip()
        or parent["research"].get("next_question")
        or parent["question"]
    )
    old = parent["lab"]
    title = (parent["title"][:124] + " · " + q[:30])[:160]
    if old.get("kind") in ("taskbench", "pretrained"):
        key = old.get("task_id") or "readout"
        child = make_task(
            ws, kb, key, req.model_copy(update={"goal": q}), parent=parent
        )
        child["title"] = title
    else:
        fields = {k: parent[k] for k in ResearchInput.model_fields if k in parent}
        fields.update(
            question=q,
            title=title,
            goal="diagnosis",
            rounds=req.rounds,
            research_mode=req.research_mode,
            max_minutes=req.max_minutes,
        )
        spec = ResearchInput(**fields)
        runtime = (
            project.inspect_runtime(parent["resources"])
            if parent.get("resources")
            else None
        )
        child = begin(ws, kb, spec, runtime=runtime)
        for name in (
            "resources",
            "brief",
            "intake_id",
            "materials",
            "model_shape",
            "use_model",
            "use_code",
            "use_project",
            "torch_project",
            "use_native",
            "native_entry",
            "training_target",
        ):
            if name in parent:
                child[name] = parent[name]
        if "resources" in child:
            root = ws.folder(child["id"])
            project.prepare(root, child)
            for p in (ws.folder(rid) / "private").glob("*"):
                if (
                    p.is_file()
                    and not p.is_symlink()
                    and p.name not in ("fit.npz", "target.npz", "pilot.npz")
                    and not p.name.startswith("diagnosis-")
                ):
                    copy2(p, root / "private" / p.name)
    child["research"] = empty(rid)
    child["research"]["prior"] = dict(
        question=parent["question"],
        conclusion=parent.get("conclusion"),
        history=parent["research"]["history"],
        analysis=old.get("analysis", "")[:1400],
    )
    child["research"]["exploration_only"] = True
    child["goal"] = "diagnosis"
    child["lab"]["next_question"] = q
    child["lab"]["analysis"] = f"父研究仅作历史线索。{old.get('analysis', '')[:1200]}"
    return child


def router(ws, jobs, loader):
    from .taskstudy import make_task

    api = APIRouter(prefix="/api")

    @api.get("/tasks")
    def tasks():
        profiles = {
            "default": ws.home / "taskbench",
            **{
                d.name: d
                for d in (ws.home / "taskbench-extended").glob("*")
                if d.is_dir() and not d.is_symlink()
            },
        }
        return [
            dict(
                t,
                profiles=[
                    dict(
                        id=name,
                        holdout_available=not (
                            path / (t["id"] + ".used.json")
                        ).exists(),
                        note=m.get("note", ""),
                        counts=m.get("counts", {}),
                    )
                    for name, path in profiles.items()
                    if (path / (t["id"] + ".npz")).exists()
                    and (m := read_json(path / (t["id"] + ".json")))
                ],
                available=any(
                    (path / (t["id"] + ".npz")).is_file() for path in profiles.values()
                ),
                holdout_available=not (
                    ws.home / "taskbench" / (t["id"] + ".used.json")
                ).exists(),
            )
            for t in taskmetrics.catalog()
        ]

    @api.post("/tasks/{task}/start", status_code=201)
    def start(task: str, request: Request):
        try:
            with jobs.lock:
                return jobs.submit(make_task(ws, jobs.kb, task, request))
        except ValueError as e:
            raise HTTPException(422, str(e)) from None

    @api.post("/runs/{rid}/continue", status_code=201)
    def further(rid: str, request: Request):
        try:
            with jobs.lock:
                parent = loader(rid, ws)
                item = branch(ws, jobs.kb, parent, request)
                result = jobs.submit(item)
                save_json(
                    ws.home / "branches" / rid / (item["id"] + ".json"),
                    dict(id=item["id"], question=item["question"], time=timestamp()),
                )
                return result
        except ValueError as e:
            raise HTTPException(422, str(e)) from None

    return api
