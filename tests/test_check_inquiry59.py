"""Check 5.9 records offline, preserving holdout and 5.8 requirements."""

from copy import deepcopy

import pytest

from autorerep.openlab import inquiry as iq
from test_check_inquiry58 import probe_study, write
from test_check_open_study import fixture
from tools.check_open_study import check, read


def save(root, run):
    t = run["lab"]["trials"][0]
    for name, value in [
        ("run", run),
        ("takeover", run["lab"]["takeover"]),
        ("E1.inquiry", t["inquiry"]),
        ("E1.design", t["plan"]),
        ("E1.audit", t["audit"]),
    ]:
        write(root / f"{name}.json", value)


def notebook(root, *, paired=False, decision="select"):
    run, q = probe_study(root)
    run["engine_version"] = "5.9"
    t = run["lab"]["trials"][0]
    fit = run["lab"]["takeover"]["fit_signals"]
    fit.update(errors=dict(mean=2), dynamics=dict(steps=80), layers=[{"name": "layer"}])
    evidence = iq.facts(fit)[:2]
    h = dict(
        claim=q["diagnosis"],
        site="layer",
        evidence=[0, 1],
        parents=[],
        id="H1",
        status="unresolved",
    )
    plan = t["plan"]
    del plan["design_review"]
    sketch = (
        iq.Sketch(terms=[], candidate="h + 1", control="h - 1", a_only="2*h", b_only="h/2")
        if paired
        else iq.SingleSketch(candidate="h + 1", control="h - 1")
    )
    log = []
    for r in [*q["history"], q]:
        r.update(
            workspace_version=1,
            hypothesis=1,
            site="layer",
            evidence=evidence,
            equations=sketch.model_dump(),
            probe_code=iq.compile_sketch(sketch),
            formal_control="redesign",
        )
        if not paired:
            r["contributions"] = r["contributions"][:1]
            if r["measurements"]:
                for arm in ("a_only", "b_only"):
                    del r["measurements"]["arms"][arm], r["measurements"]["separation"][arm]
        log.append(
            dict(
                tool="probe",
                hypothesis="H1",
                site="layer",
                code=r["probe_code"],
                result=deepcopy(r["measurements"]),
            )
        )
    q.update(workspace=log, hypotheses=[h], active_hypothesis="H1", memories=[])
    q.update(expected="baseline", verdict="contradicted")
    if decision == "select":
        q.update(candidate_arm="b_only" if paired else "control", formal_control="candidate")
        synthetic = dict(
            shape=[3],
            operator=">=",
            threshold=0,
            expected=-1,
            expression="h.mean()",
            example=[1],
            counterexample=[-1],
            example_value=1,
            counterexample_value=-1,
        )
        note = dict(
            operator=">=",
            threshold=0,
            example=[1],
            counterexample=[-1],
            probe="h.mean()",
            counterexample_expected=-1,
            metric=plan["metric"],
            margin=0,
        )
        q.update(witness_attempts=[dict(note=note, check=deepcopy(synthetic))])
        plan.update(iq.transfer(q))
        plan.update(
            from_probe="candidate",
            candidate_arm=q["candidate_arm"],
            contributions=q["contributions"],
            synthetic_check=synthetic,
            operator=">=",
            threshold=0,
            counterexample_expected=-1,
        )
        if paired:
            src = read(root / "E1.source.json")
            src.update(unit=src["units"]["U2"], method=src["methods"]["M2"])
            write(root / "E1.source.json", src)
            plan["source"] = "second"
    else:
        q["workspace"].pop()
        for key in ("equations", "probe_code", "predicted_at", "measured_at"):
            del q[key]
        q.update(no_probe=True, measurements={}, verdict="unavailable", action="revise")
        if decision == "diagnosis":
            plan.update(mode="observation", observation_only=True, unit_id="", method_id="")
            q.update(action="abandon", contributions=[])
            t["audit"]["validity"] = "U"
            src = read(root / "E1.source.json")
            write(root / "E1.source.json", dict(units=src["units"], methods=src["methods"]))
        else:
            plan.update(mode="gradient", contributions=q["contributions"])
    save(root, run)
    return run, t, q


@pytest.mark.parametrize("paired", [True, False])
@pytest.mark.parametrize("decision", ["select", "custom", "diagnosis"])
def test_fit_inquiry_alone_never_passes(tmp_path, paired, decision):
    notebook(tmp_path, paired=paired, decision=decision)
    report = check(tmp_path)
    assert report["errors"] == ["没有可复算的实验输出"]
    assert report["unscored"] == 1 and report["recomputed"] == 0 and not report["ok"]
    assert report["selected"] is None and not report["inquiries"][0]["scored"]
    obs = report["inquiries"][0]["observations"]
    assert [x["verdict"] for x in obs] == (
        ["unavailable", "contradicted"] if decision == "select" else ["unavailable"]
    )


def test_unresolved_synthetic_witness_preserves_draft_only(tmp_path):
    run, t, q = notebook(tmp_path)
    q.update(action="abandon")
    w = t["plan"]["synthetic_check"]
    w.update(issue="not a counterexample", counterexample_value=0)
    q["witness_attempts"][-1]["check"] = w
    save(tmp_path, run)
    assert check(tmp_path)["errors"] == ["没有可复算的实验输出"]
    q.update(action="retain")
    save(tmp_path, run)
    assert "E1" in check(tmp_path)["errors"][0]


@pytest.mark.parametrize(
    "fault",
    [
        "arm",
        "source",
        "extra",
        "history",
        "evidence",
        "synthetic",
        "same_arm",
        "projection",
        "candidate",
        "parents",
        "log",
        "missing",
        "missing_arm",
        "version",
    ],
)
def test_promotion_or_lineage_change_rejected(tmp_path, fault):
    run, t, q = notebook(tmp_path)
    plan = t["plan"]
    if fault == "arm":
        q.update(expected="a_only")
    if fault == "source":
        q["contributions"][0]["method_title"] = "wrong"
    if fault == "extra":
        q["measurements"]["arms"]["a_only"] = q["measurements"]["arms"]["candidate"]
    if fault == "missing_arm":
        del q["measurements"]["arms"]["control"]
    if fault == "history":
        q["history"][0]["action"] = "retain"
    if fault == "evidence":
        q["evidence"][0] = "unknown"
    if fault == "synthetic":
        plan["synthetic_check"]["counterexample_value"] = 0
        q["witness_attempts"][-1]["check"] = plan["synthetic_check"]
    if fault == "same_arm":
        q["formal_control"] = plan["from_probe"] = "control"
    if fault == "projection":
        plan["math"] = "h * 3"
    if fault == "candidate":
        plan["candidate_arm"] = "candidate"
    if fault == "parents":
        q["hypotheses"][0]["parents"] = ["E1"]
    if fault == "log":
        q["workspace"][0]["result"] = {"eligible": True}
    if fault == "missing":
        q["workspace"].pop()
    if fault == "version":
        run.pop("engine_version")
    save(tmp_path, run)
    result = check(tmp_path)
    assert not result["ok"] and "E1" in result["errors"][0] and result["selected"] is None


def test_custom_requires_sources_and_diagnosis_cannot_promote(tmp_path):
    run, t, q = notebook(tmp_path, decision="custom")
    t["plan"]["contributions"] = q["contributions"] = []
    save(tmp_path, run)
    assert "E1" in check(tmp_path)["errors"][0]
    run, t, q = notebook(tmp_path, decision="diagnosis")
    t["audit"].update(eligible=True, validity="V", direction=1, level="F")
    save(tmp_path, run)
    assert "E1" in check(tmp_path)["errors"][0]


@pytest.mark.parametrize("fault", ["cohort", "task", "source", "holdout", "disabled", "status"])
def test_memories_cannot_cite_holdout_or_override_audit(tmp_path, fault):
    run, t, q = notebook(tmp_path, decision="diagnosis")
    run.update(id="here", cohort="benchmark")
    old = dict(
        source="older",
        task=run["card"]["task"],
        model="other",
        scope="other optimizer",
        trial="E2",
        level="F",
        cohort="different",
    )
    q["memories"] = [old]
    save(tmp_path, run)
    assert check(tmp_path)["errors"] == ["没有可复算的实验输出"]
    if fault == "cohort":
        old["cohort"] = "benchmark"
    if fault == "task":
        old["task"] = "restoration"
    if fault == "source":
        old["source"] = "here"
    if fault == "holdout":
        old["trial"] = "T1"
    if fault == "disabled":
        run["memory_off"] = True
    if fault == "status":
        q["hypotheses"][0]["status"] = "supported"
    save(tmp_path, run)
    assert "E1" in check(tmp_path)["errors"][0]


def test_observation_and_dynamics_are_fit_only(tmp_path):
    run, t, q = notebook(tmp_path, decision="custom")
    prefix = dict(scope="fit_train_prefix", rows=11, site="layer")
    obs = dict(**prefix, target="project", replay_steps=80, baseline_loss=2, values={"p": 3.0})

    def arm(loss):
        return dict(
            loss=loss,
            benefit=2 - loss,
            learned_benefit=2 - loss,
            without_operator_loss=loss,
            trajectory=[dict(step=1)],
        )

    dyn = dict(
        **prefix,
        mode="gradient",
        steps=1,
        warmup=2,
        arms=dict(candidate=arm(1), control=arm(3), baseline=arm(2)),
    )
    for tool, out in (("observe", obs), ("dynamics", dyn)):
        q["workspace"].append(dict(tool=tool, hypothesis="H1", site="layer", result=out))
    q["workspace"].insert(
        0, dict(tool="observe", phase="initial", hypothesis="", site="layer", result=obs)
    )
    q.update(dynamics=dyn)
    q["workspace"].insert(
        0, dict(tool="observe", phase="initial", hypothesis="", result={}, error="failed")
    )
    q["workspace"].append(
        dict(
            tool="probe",
            hypothesis="H1",
            code="",
            result={},
            error="模型未返回可执行的登记内容，进度已保留。",
        )
    )
    save(tmp_path, run)
    assert check(tmp_path)["errors"] == ["没有可复算的实验输出"]
    q["workspace"][-1]["result"] = {"benefit": 1.0}
    save(tmp_path, run)
    assert "E1" in check(tmp_path)["errors"][0]
    q["workspace"][-1]["result"] = {}
    dyn["arms"]["control"]["benefit"] = 0
    save(tmp_path, run)
    assert "E1" in check(tmp_path)["errors"][0]
    dyn["arms"]["control"]["benefit"] = -1
    obs["scope"] = "target"
    save(tmp_path, run)
    assert "E1" in check(tmp_path)["errors"][0]


@pytest.mark.parametrize("fault", ["code", "plan", "kind", "old", "approved", "target"])
def test_executable_registration_is_exact_and_versioned(tmp_path, fault):
    run = fixture(tmp_path)
    run["engine_version"] = "5.9"
    t = run["lab"]["trials"][0]
    r = dict(kind="executable_check", plan=deepcopy(t["plan"]), code=t["attempts"][0]["code"])
    path = tmp_path / "E1.v1.review.json"
    write(path, r)
    write(tmp_path / "run.json", run)
    result = check(tmp_path)
    assert result["ok"] and result["recomputed"] == 2 and result["trials"][-1]["level"] == "A"
    if fault == "code":
        r["code"] = "pass"
    if fault == "plan":
        r["plan"]["threshold"] = 1
    if fault == "kind":
        r["kind"] = "unchecked"
    if fault == "old":
        run.pop("engine_version")
    if fault == "approved":
        r = {"approved": True}
    if fault == "target":
        run["lab"]["target"]["audit"]["comparisons"][1]["low"] += 1
        write(tmp_path / "T1.audit.json", run["lab"]["target"]["audit"])
    write(path, r)
    write(tmp_path / "run.json", run)
    assert not check(tmp_path)["ok"]
