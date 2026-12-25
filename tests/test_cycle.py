"""End-to-end goal intake and evidence transitions with a deterministic test transport."""

from io import BytesIO
from threading import Event
from zipfile import ZipFile

import numpy as np
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from autorerep.local import Workspace, save_json
from autorerep.openlab import cycle, workbench
from autorerep.openlab import repoagent as ra
from autorerep.openlab.workflow import OpenResearch
from autorerep.server import create_app


@pytest.fixture
def ws(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOREREP_KEY_FILE", str(tmp_path / "missing"))
    monkeypatch.setenv("AUTOREREP_KB", "")
    w = Workspace(tmp_path)
    w.update({"api_key": "sk-" "offline-only-fake-key", "model": "deepseek-flash"})
    return w


def make_study(ws):
    src = ra.source_dir(ws, "test")
    save_json(
        src / "meta.json",
        {
            "title": "Example",
            "metric": "accuracy",
            "dataset": "iris",
            "goal": "Improve generalization",
        },
    )
    workbench.dataset_file(src, "iris", 17, None)
    (src / "source").mkdir()
    (src / "source" / "model.py").write_text("def predict(x): return x")
    return ra.create_study(
        ws,
        "test",
        ra.Start(goal="Improve generalization", rounds=2, gpu=False),
        workbench={"intent": "intervene"},
    )


def test_intake_to_one_workbench_and_archive(ws, monkeypatch):
    def pause(agent):
        agent.s.update(status="paused")
        agent.save()

    monkeypatch.setattr(ra.ProjectAgent, "run", pause)
    z = BytesIO()
    with ZipFile(z, "w") as bundle:
        bundle.writestr("real/train.py", "raise RuntimeError('never run on host')")
        bundle.writestr("real/nested/model.py", "class UnusualLayer: pass")
    n = 92
    buf = BytesIO()
    np.savez(
        buf,
        X=np.arange(n * 8).reshape(n, 2, 4),
        y=np.arange(n) % 2,
        groups=np.arange(n),
        role=np.repeat(["fit", "pilot", "diagnosis", "target"], [24, 8, 40, 20]),
    )
    with TestClient(create_app(ws)) as app:
        resp = app.post(
            "/api/intake",
            data={"dataset": "npz", "autonomous_lab": "true"},
            files={
                "data": ("data.npz", buf.getvalue()),
                "code": ("source.zip", z.getvalue()),
                "model": ("new.pth", b"weights"),
            },
        )
        assert resp.status_code == 200, resp.text
        draft = resp.json()
        spec = draft["source_protocol"]
        confirmed = app.post(
            f"/api/intake/{draft['id']}/protocol",
            json={
                "confirmed": True,
                "revision": spec["revision"],
                "constraints": {"seed": 6, "metric": "accuracy"},
                "values": {
                    f["key"]: f["value"] or "Declared by the test project"
                    for f in spec["fields"]
                },
            },
        )
        assert confirmed.status_code == 200, confirmed.text
        draft = confirmed.json()
        assert draft["facts"]["input_shape"] == [2, 4]
        assert "nested/model.py" in draft["facts"]["source_files"]
        draft["directions"] = [
            {
                "kind": "intervene",
                "id": "a",
                "objective": "Reduce errors",
                "title": "Original",
                "scope": "Use local data",
                "success": "Improve accuracy",
            }
        ]
        save_json(ws.home / "intake" / draft["id"] / "draft.json", draft)
        url = "/api/intake/" + draft["id"] + "/launch"
        payload = {
            "direction": "a",
            "autonomous_lab": True,
            "locale": "fr",
            "rounds": 3,
            "resources": {"memory_mb": 4000, "timeout": 122, "torch": True},
        }
        reply = app.post(url, json=payload)
        assert reply.status_code == 201, reply.text
        study = reply.json()
        rid = study["id"]
        assert study["lab"]["kind"] == "autonomous" and study["stage"] == "Grounding"
        assert study["locale"] == "fr" and "frames" not in study
        assert app.post(url, json=payload).status_code == 409
    root = ws.folder(rid)
    assert (root / "work" / "uploaded_checkpoint.pth").read_bytes() == b"weights"
    assert {p.name for p in (root / "explore").iterdir()} == {"fit.npz", "pilot.npz"}
    assert not (ws.home / "project-runs" / rid).exists()
    with TestClient(create_app(ws)) as app:
        path = "/api/runs/" + rid
        assert app.get(path).json()["resources"]["timeout"] == 122
        assert (
            app.patch(path, json={"archived": True, "title": "New title"}).status_code
            == 200
        )
        assert app.get("/api/runs").json()[0]["archived"]
        assert app.get("/api/projects/runs/" + rid).json()["title"] == "New title"
        assert app.get(path + "/report.md").status_code == 200
        with ZipFile(BytesIO(app.get(path + "/bundle.zip").content)) as archive:
            assert "changes.diff" in archive.namelist()
            assert not any(
                "private" in p or p.endswith(".npz") for p in archive.namelist()
            )


def test_materials_reject_shared_groups(ws):
    root = ws.home / "draft"
    root.mkdir()
    b = BytesIO()
    np.savez(
        b,
        X=np.ones((40, 7)),
        y=np.arange(40) % 3,
        groups=np.zeros(40, int),
        role=np.repeat(["fit", "pilot", "diagnosis", "target"], 10),
    )
    from fastapi import UploadFile

    with pytest.raises(ValueError):
        workbench.inspect(
            root,
            "npz",
            17,
            UploadFile(BytesIO(b.getvalue()), filename="test.npz"),
            None,
            None,
        )


def task():
    return {
        "entry": "model.py",
        "architecture": "Net",
        "checkpoint": "none",
        "sites": ["layer"],
        "modifiable": ["layer"],
        "sample_unit": "image",
        "relations": ["paired"],
        "procedure": "fitted",
        "estimand": "sensitivity",
        "baseline": "unmodified",
        "scope": "layer",
        "observations": [
            {
                "title": "sensitivity",
                "finding": "mean 3",
                "command": 1,
                "sites": ["layer"],
            }
        ],
    }


def hypotheses():
    h = {
        "claim": "representation change",
        "estimand": "sensitivity",
        "site": "layer",
        "prediction": "positive",
        "falsifier": "negative",
        "observations": ["O1"],
    }
    return {
        "hypotheses": [h, dict(h, claim="measurement artifact")],
        "choose_index": 0,
        "parents": ["O1"],
    }


def choice(i, role):
    return {
        "method": "M" + i,
        "unit": "U" + i,
        "role": role,
        "status": "confirmed",
        "support": "O1",
        "reason": "measured",
        "fit": 2,
        "level": "F",
        "cost": 1,
        "controls": 1,
        "diagnostics": 1,
    }


def methods():
    return [
        choice(str(i), r)
        for i, r in enumerate(("specialist", "baseline", "confirmation"))
    ]


class Transport:
    def __init__(self, steps):
        self.steps = iter(steps)
        self.stages = []

    def bind_tools(self, tools, **kw):
        self.tools = {t.name for t in tools}
        return self

    def invoke(self, messages):
        step = next(self.steps)
        self.stages.append(messages[0].content)
        if isinstance(step, str):
            return AIMessage(content=step)
        name, args = step
        assert name in self.tools
        if name == "ground":
            assert "search_units" not in self.tools and "evaluate" not in self.tools
        if name == "hypothesize":
            assert "read_units" not in self.tools
        return AIMessage(
            content="",
            tool_calls=[
                {"name": name, "args": args, "id": "t" + str(len(self.stages))}
            ],
        )


def fake_run(root, command, *args, **kwargs):
    if "prediction_file" in kwargs:
        query = kwargs["readonly"]["data"] / "query.npz"
        with np.load(query) as f:
            assert "y" not in f.files
            x = f["X"][:, 0]
        np.savez(
            kwargs["prediction_file"],
            specialist=x + 1,
            confirmation=x**2,
            baseline=x**0.5,
            control=np.sin(x) * 0.001,
        )
    return {
        "returncode": 0,
        "output": "RESULT 3\n",
        "device": "cpu",
        "seconds": 0.1,
        "executed_files": ["model.py"],
    }


def test_exhausted_invalid_measurements_cannot_be_fixed_by_more_fit_code():
    state = {
        "stage": "Evidence Hub",
        "files": [],
        "panels": 2,
        "hypothesis_panels": 2,
        "evidence": [
            {"kind": "hypothesis", "gate": False},
            {"kind": "hypothesis", "gate": False},
        ],
    }
    assert "use finish" in cycle.engineering_notes(state)[0]
    state["evidence"][0]["gate"] = True
    assert not cycle.engineering_notes(state)


def test_uncertain_margin_does_not_imply_zero_is_in_the_gain_interval():
    e = {
        "kind": "hypothesis",
        "scoring": "psnr",
        "validity": "U",
        "means": {"specialist": 25.062, "baseline": 24.123},
        "checks": [
            {"name": "increment", "margin": 0.439, "low": -0.005, "high": 0.913}
        ],
    }
    text = cycle.contrast_readout(e)[1]
    assert "+0.495" in text and "+1.413" in text and "0.5 dB" in text
    e.update(validity="X", checks=[{"name": "control_1_lower", "high": -0.002}])
    assert "配对对照" in cycle.contrast_readout(e)[1]


def test_readout_keeps_zero_threshold_consistent_with_the_panel():
    e = {
        "kind": "hypothesis",
        "scoring": "miou",
        "n_groups": 40,
        "validity": "U",
        "means": {"specialist": 0.89, "baseline": 0.88},
        "checks": [{"name": "increment", "margin": 0.01, "low": -0.002, "high": 0.02}],
    }
    assert cycle.findings.panel(e)["performance"]["minimum"] == 0
    assert "Required gain 0." in cycle.contrast_readout(e)[0]
    assert "登记下限为 0。" in cycle.contrast_readout(e)[1]


def test_readout_is_grounded_in_scored_contrasts_not_narrative_predictions():
    row = {
        "id": "P1",
        "scoring": "psnr",
        "checks": [{"name": "increment", "low": -0.005}],
        "analysis": "The unobserved target looks positive.",
        "protocol": "Not an observation.",
    }
    view = cycle.measured_readout({"evidence": [row]})[0]
    assert view["checks"] == row["checks"]
    assert "analysis" not in view and "protocol" not in view


@pytest.mark.parametrize("as_card", [False, True])
def test_complete_paper_cycle_and_no_model_veto(ws, monkeypatch, as_card):
    s = make_study(ws)
    # Replay the original V1 transport. Its synthetic cards have no source relations.
    s.pop("kernel_version", None)
    s["cards"] = {
        c["unit"] + "/" + c["method"]: {
            "unit_id": c["unit"],
            "method_id": c["method"],
            "method_title": "Test",
            "unit_title": "Test",
        }
        for c in methods()
    }
    monkeypatch.setattr(cycle.repoexec, "run", fake_run)
    routes = methods()
    if as_card:
        routes[0]["method"] = "U0/M0"
    probe = {
        "method": routes[0]["method"],
        "condition": "sufficient signal",
        "command": "fit",
        "minimum": 2,
        "maximum": 4,
    }
    formal = {
        "command": "python probe.py",
        "measurement": "sensitivity",
        "manipulation": "paired",
        "level": "F",
        "specialist_min": 1,
        "confirmation_min": 1,
        "baseline_min": 0,
        "increment": 0.1,
        "control_tolerance": 0.2,
    }
    direction = {
        "evidence_id": "P1",
        "target": "layer",
        "operation": "rescale",
        "scope": "one layer",
        "predicted_change": "increase",
        "invariants": ["log_loss"],
        "control": "paired",
        "stop": "one test",
    }
    client = Transport(
        [
            ("shell", {"command": "python model.py"}),
            ("ground", task()),
            ("hypothesize", hypotheses()),
            ("prerequisite", probe),
            (
                "route_methods",
                {
                    "methods": routes,
                    "controls": [
                        {
                            "arm_a": "first independent mask",
                            "arm_b": "second independent mask",
                            "mechanism": "matched_intensity",
                            "zero_under_claim": "exchangeable draws",
                            "sensitivity": "a spatial bias favors the first mask",
                        }
                    ],
                    "rationale": "compare",
                },
            ),
            ("test_hypothesis", formal),
            "I disagree but have no new measurements.",
            ("direction", direction),
            (
                "finish",
                {
                    "report": "Fit only, no performance claim.",
                    "en": "Pending",
                    "zh": "待验证",
                    "fr": "En attente",
                },
            ),
            ("publish", {"en": "Pending", "zh": "待验证", "fr": "En attente"}),
        ]
    )
    OpenResearch(ws, None, s, Event(), client).run(s)
    assert s["status"] == "completed", s["summary"]
    assert s["executive_summary"]["fr"].endswith("En attente")
    assert (
        s["calls"][-1]["role"] == "Results editor"
        and "P1 支持" in s["executive_summary"]["zh"]
    )
    assert s["prerequisites"][0]["status"] == "confirmed"
    assert s["prerequisites"][0]["method"] == "M0"
    assert len(s["evidence"]) == 1 and s["evidence"][0]["direction"] == 1
    assert s["directions"][0]["parents"] == ["P1"] and s["validated"] == []
    (decision,) = s["hub"]["decisions"]
    assert decision["evidence"] == "P1" and decision["level"] == "F"
    assert decision["gate"] and decision["choice"] == "validate"
    assert decision["selected"] == "D1" and s["hub"]["status"] == "closed"
    assert s["review_pending"] == "" and "disagree" in s["evidence"][0]["analysis"]
    assert "ids" not in ra.visible(s)
    assert not s["project"]["holdout_used"]
    cycle.continue_study(s, "Continue the same goal")
    assert s["hub"]["status"] == "exploring" and s["hub"]["decisions"] == [decision]
    assert s["stage"] == "Intervention" and s["notes"][-1]["report"].startswith(
        "Fit only"
    )
    assert s["executive_summary"] == {}


def test_geometry_readout_uses_measured_cloud_not_agent_transcription():
    study = {
        "status": "completed",
        "project": {"geometry": [{"name": "test", "point": 0.082949, "rel": 0.044423}]},
        "executive_summary": {"en": "misread subgroup"},
    }
    for text in ra.display_summary(study).values():
        assert "8.29 cm / 4.44%" in text
    assert study["executive_summary"]["en"] == "misread subgroup"


def test_failed_pipeline_with_a_fallback_zero_is_neither_support_nor_refutation():
    failure = {
        "returncode": 0,
        "output": "Traceback (most recent call last):\nBrokenPipeError\n0.0\n",
    }
    valid = {"returncode": 0, "output": "0.0\n"}
    assert cycle.failed_probe(failure)
    assert not cycle.failed_probe(valid)
    original = {"source": 1, "value": 0.0, "status": "falsified"}
    state = {
        "commands": [failure, valid],
        "prerequisites": [original, {**original, "source": 2}],
    }
    rejected, measured = cycle.checked_prerequisites(state)
    assert rejected["status"] == "unresolved" and "value" not in rejected
    assert (
        original["status"]
        == rejected["original_status"]
        == measured["status"]
        == "falsified"
    )
    assert measured["value"] == rejected["original_value"] == 0.0


def test_failed_probes_never_imply_eligibility(ws):
    s = make_study(ws)
    s["cards"] = {"U0/M0": {}}
    s["grounding"] = {"observations": []}
    s["prerequisites"] = [{"method": "M0", "id": "K1", "status": "falsified"}]
    with pytest.raises(ValueError, match="eligible citation"):
        cycle.choose(s, [cycle.Choice(**dict(methods()[0], support="K1"))])


@pytest.mark.parametrize(
    "signal,guard,valid",
    [
        ("exploratory", True, True),
        ("contradicted", True, False),
        ("exploratory", False, False),
    ],
)
def test_only_independent_holdout_supports_validation(ws, signal, guard, valid):
    s = make_study(ws)
    bind_observation(s)
    e = {
        "id": "T1",
        "node": "D1",
        "stage": "target",
        "validity": "V",
        "direction": 1,
        "reviewed": True,
        "guard_checks": [{"passed": guard}],
        "prediction_test": {"state": signal},
        "guards": {"log_loss": 0},
        "reason": "paired",
    }
    e["from"] = "E1"
    if s.get("kernel_version") == 2:
        e.update(
            site_test=s["directions"][0]["site_test"],
            mechanism_check={
                "state": "confirmed" if signal == "exploratory" else signal
            },
            verification_blocked=signal != "exploratory",
        )
    cycle.intervention_result(s, e)
    assert bool(s["validated"]) is valid
    assert s["evidence"][-1]["level"] == ("A" if valid else None)


def bind_observation(s):
    s["grounding"] = {"observations": [{"id": "O1", "command": 1, "sites": ["net"]}]}
    s["commands"] = [
        {"returncode": 0, "executed_files": ["net.py"], "output": "measured"}
    ]
    s["hypotheses"] = [
        {"id": "H1", "observations": ["O1"], "site": "net", "falsifier": "negative"}
    ]
    s["evidence"] = [
        {
            "id": "P1",
            "validity": "V",
            "level": "F",
            "site": "net",
            "direction": 1,
            "gate": True,
            "route": "R1",
            "hypothesis": "H1",
            "telemetry": [{"stage": "diagnosis", "executed_files": ["net.py"]}],
        }
    ]
    s["directions"] = [
        {
            "id": "D1",
            "target": "net",
            "hypothesis": "H1",
            "invariants": ["log_loss"],
            "parents": ["P1"],
            "operation": "scale",
            "control": "sham",
        }
    ]
    if s.get("kernel_version") == 2:
        plan = {"source": "net.py", "site": "net", "sign": "higher"}
        s["evidence"][0].update(
            site_test=plan,
            mechanism_check={"state": "confirmed", "source": "net.py"},
        )
        s["evidence"][0]["telemetry"].insert(
            0,
            {
                "stage": "pilot",
                "executed_files": ["net.py"],
                "bypass": {"specialist": 1, "confirmation": 2},
            },
        )
        s["directions"][0]["site_test"] = plan


def test_positive_relative_to_original_can_continue_without_claiming_success(ws):
    s = make_study(ws)
    bind_observation(s)
    s["panels"] = 2
    s["evaluations"] = [
        {
            "id": "E1",
            "node": "D1",
            "stage": "diagnosis",
            "reviewed": True,
            "validity": "U",
            "direction": None,
            "eligible": False,
            "verdict": "unresolved",
            "comparisons": [
                {"against": "baseline", "low": 0.01},
                {"against": "control", "low": -0.02},
            ],
            "reason": "control unresolved",
        }
    ]
    cycle.intervention_result(s, s["evaluations"][0])
    readout = cycle.facts_summary(s)["zh"]
    assert "优于原模型" in readout and "完整比较待补证" in readout
    trial = s["evaluations"][0]
    trial.update(
        metric="accuracy", guard_checks=[{"metric": "log_loss", "passed": True}]
    )
    trial["comparisons"][0].update(delta=0.035, high=0.055)
    text = cycle.trial_readout(s)
    assert "+3.5" in text["zh"] and "log_loss 保护要求通过" in text["zh"]
    assert "control" in text["en"] and "témoin" in text["fr"]
    trial["guard_checks"][0]["passed"] = False
    assert "保护要求未通过" in cycle.trial_readout(s)["zh"]
    agent = ra.ProjectAgent(ws, None, s, Event())
    tools = {
        t.name: t
        for t in cycle.available(agent, agent.file_tools() + agent.decision_tools())
    }
    args = {"report": "no decisive comparison", "zh": "结束", "en": "done", "fr": "fin"}
    assert "E1 already ran" in tools["finish"].invoke(args)
    assert "direction" in tools and "verify" not in tools and not s["validated"]
    assert cycle.intervention_options(s) == [
        {"evidence_id": "P1", "target": "net", "hypothesis": "H1"}
    ]
    assert "Report saved" in tools["finish"].invoke(args)
    assert s["status"] == "completed" and not s["project"]["holdout_used"]
    s["panels"] = 1
    assert not cycle.intervention_options(s)


def test_old_positive_cannot_overrule_later_functional_limit(ws):
    s = make_study(ws)
    bind_observation(s)
    s["evaluations"] = [
        {
            "node": "D1",
            "stage": "diagnosis",
            "verdict": "supported",
            "reviewed": True,
            "eligible": True,
            "prediction_test": {"state": "exploratory"},
            "guard_checks": [{"passed": True}],
            "guards": {"log_loss": 0},
            "comparisons": [{"low": 0.17}],
        }
    ]
    assert ra.best(s)
    s["evidence"].append(dict(s["evidence"][0], id="P2", direction=-1, gate=False))
    assert not ra.best(s)
    s["evidence"].pop()
    s["evidence"][0]["telemetry"][-1]["executed_files"] = ["different.py"]
    assert not ra.best(s)


@pytest.mark.parametrize("explicit", [True, False])
def test_researcher_may_revise_with_mixed_sources_without_promoting_notes(ws, explicit):
    s = make_study(ws)
    bind_observation(s)
    s["grounding"]["model"] = {"sites": ["net"], "modifiable": ["net"]}
    s["route"] = [{"id": "memo"}]
    s["prerequisites"] = [{"id": "K1", "status": "confirmed"}]
    s["active_hypothesis"] = "H1"
    cycle.switch(s, "Method Router")
    a = ra.ProjectAgent(ws, None, s, Event())
    tools = {t.name: t for t in cycle.available(a, a.file_tools() + a.decision_tools())}
    frame = a.active
    tools["revisit"].invoke(
        {"reason": "repair null", "mode": "reroute", "hypothesis_id": "H1"}
    )
    assert a.active is frame
    revised = dict(hypotheses()["hypotheses"][0], site="net", observations=["O1", "K1"])
    args = {
        "hypotheses": [revised],
        "parents": ["H1", "P1", "memo", "K1"],
        "choose_index": 0,
    }
    with pytest.raises(ValueError, match="earlier formal"):
        tools["hypothesize"].invoke(dict(args, parents=["memo", "K1"]))
    with pytest.raises(ValueError, match="genuine O"):
        tools["hypothesize"].invoke(
            dict(args, hypotheses=[dict(revised, observations=["K1"])])
        )
    tools["hypothesize"].invoke(args if explicit else dict(args, parents=[]))
    h = s["hypotheses"][-1]
    assert h["id"] == "H2" and h["parents"] == (["H1", "P1"] if explicit else ["H1"])
    assert h["context_ids"] == (["memo", "K1"] if explicit else ["K1"])
    assert h["observations"] == ["O1"] and "revisiting" not in s
    assert s["active_hypothesis"] == "H2" and s["stage"] == "Method Router"


def test_combined_method_reference_is_normalized_only_for_exact_read_pair(ws):
    s = make_study(ws)
    bind_observation(s)
    s["cards"] = {c["unit"] + "/" + c["method"]: {} for c in methods()}
    options = [
        cycle.Choice(**dict(c, unit=c["unit"] + "/" + c["method"])) for c in methods()
    ]
    _, record = cycle.choose(s, options)
    assert [r["unit"] for r in record] == ["U0", "U1", "U2"]
    options[0].unit = "U0/M1"
    with pytest.raises(ValueError, match="actual unit"):
        cycle.choose(s, options)


def test_support_can_lead_to_another_experiment_without_consuming_target(
    ws, monkeypatch
):
    s = make_study(ws)
    bind_observation(s)
    s["evaluations"] = [{"id": "E1"}]
    s["panels"] = 2
    cycle.switch(s, "Evidence Hub")
    a = ra.ProjectAgent(ws, None, s, Event())
    monkeypatch.setattr(cycle, "best", lambda _: s["evaluations"][0])
    monkeypatch.setattr(ra, "best", lambda _: s["evaluations"][0])
    monkeypatch.setattr(a, "measure", lambda x: x)
    tools = {t.name: t for t in cycle.available(a, a.file_tools() + a.decision_tools())}
    saved = tools["finish"].invoke({"report": "a", "en": "a", "fr": "a", "zh": "a"})
    assert "fresh E panel" in saved and "direction" in tools
    assert len(s["evaluations"]) == 1 and not s["project"]["holdout_used"]
    assert tools["verify"].invoke({}) == {"id": "T1", "from": "E1"}


def test_direction_retains_registered_source_after_reroute(ws, monkeypatch):
    s = make_study(ws)
    bind_observation(s)
    s["routes"] = [
        {
            "id": "R" + i,
            "hypothesis": "H1",
            "specialist": "a",
            "baseline": "b",
            "confirmation": "c",
            "methods": [{"method": "a", "unit": "U" + i}],
        }
        for i in ("1", "2")
    ]
    cycle.switch(s, "Intervention")
    a = ra.ProjectAgent(ws, None, s, Event())
    monkeypatch.setattr(a, "measure", lambda proposal: proposal)
    tool = next(
        t
        for t in cycle.available(a, a.file_tools() + a.decision_tools())
        if t.name == "evaluate"
    )
    result = tool.invoke(
        {
            "command": "run",
            "reference": "independent",
            "prediction": "positive",
            "sign": "higher",
            "rationale": "paired",
        }
    )
    assert result["units"] == ["U1"]


def test_pause_with_followup_does_not_replay_queued_code(ws):
    s = make_study(ws)
    s["pending"] = [{"name": "shell", "args": {"command": "exit"}}]
    cycle.continue_study(s, "Recheck the baseline")
    assert not s["pending"]
    assert cycle.context(s)["additional_goal"] == "Recheck the baseline"
    s.update(status="running", files=["cmd.py"])
    assert "shadow" in cycle.engineering_notes(s)[0]
    assert ra.visible(s)["executive_summary"]["zh"].startswith("正在")


def test_time_pause_reason_survives_results_editor_and_differs_from_user_stop(ws):
    s = make_study(ws)
    s.update(status="running", minutes=17, elapsed=1021)
    agent = ra.ProjectAgent(ws, None, s, Event())
    agent.route({})
    agent.event("presentation", "Executive summary updated")
    assert s["summary"] == "Time budget reached. Progress saved."
    assert "17 分钟" in ra.visible(s)["executive_summary"]["zh"]
    s.update(status="running", executive_summary={"zh": "原始摘要"})
    agent.pause.set()
    agent.route({})
    assert s["pause_reason"] == "requested"
    assert ra.visible(s)["executive_summary"]["zh"] == "原始摘要"


def test_invalid_evidence_does_not_disprove_hypothesis(ws):
    s = make_study(ws)
    bind_observation(s)
    h = s["hypotheses"][0]
    h["status"] = "invalid"
    event = dict(s["evidence"][0], kind="hypothesis")
    s["evidence"] = [dict(event, id="P2", validity="X", direction=None, level=None)]
    assert ra.visible(s)["hypotheses"][0]["status"] == "unresolved"
    s["evidence"].insert(0, event)
    assert ra.visible(s)["hypotheses"][0]["status"] == "supported"
    s["evidence"].append(dict(event, id="P3", direction=-1))
    assert ra.visible(s)["hypotheses"][0]["status"] == "unresolved"
