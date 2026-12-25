"""Synthetic archives made by the host. The independent CLI never imports their code."""

import json
import os
import sys

import numpy as np
import pytest

from autorerep.local import Workspace, read_json, save_json
from autorerep.openlab import derivation, equation_checks, fit_forecast
from autorerep.openlab.fit_inquiry import measurement_audit
from tools import audit_prospective as audit
from tools.audit_values import compare

RUN = "2" * 32
KEY = "U-D02-001/M-F03-002"


def test_replay_agrees_under_unbalanced_classes_group_sizes_and_missing_classes():
    rng = np.random.default_rng(44)
    for i in range(24):
        groups = np.repeat(np.arange(12), rng.integers(1, 8, size=12))
        folds = groups % 4
        truth = rng.choice([0, 1, 2], size=len(groups), p=[0.65, 0.25, 0.1])
        a, b = rng.dirichlet(np.ones(3 + i % 2), size=(2, len(groups)))
        data = {
            "truth": truth,
            "baseline": a,
            "candidate": b,
            "groups": groups,
            "folds": folds,
        }
        expected = fit_forecast.forecast(truth, a, b, groups, folds, tried=i + 1)
        compare(expected, audit.replay(data, i + 1))
    folds[0] = 1
    groups[0] = groups[1] = 0
    folds[1] = 0
    with pytest.raises(ValueError, match="group-disjoint"):
        audit.replay(data, 2)


@pytest.fixture
def archive(tmp_path, request):
    ws = Workspace(tmp_path)
    root = ws.folder(RUN) / "fit_inquiry"
    f = root.parent / "F1"
    (root / "reference").mkdir(parents=True)
    f.mkdir()
    y = np.array([1, 1, 0, 1])
    a = np.tile([0.7, 0.3], (4, 1))
    ref = {"truth": y, "baseline": a, "groups": np.arange(4), "folds": np.arange(4) % 2}
    np.savez(root / "reference" / "paired.npz", **ref)
    trials = []
    prior = None
    retest = getattr(request, "param", None) == "retest"
    for i in (1, 2, 3) if retest else (1, 2):
        key = f"D{i}"
        folder = root / key
        folder.mkdir()
        # Imports or module evaluation would abort. Include a helper, a branch and a docstring.
        source = f"""import numpy as np
raise RuntimeError('must never be executed')
def helper(x):
    'sample function'
    if x > 10:
        return 0
    return x
def fit_operator(h,p,y,buffers):
    shift = {1 if i == 3 else i}
    return shift
def displacement(state,h):
    return state if h > 0 else 0
"""
        (folder / "candidate.py").write_text(source, encoding="utf8")
        formal = derivation.record(
            source,
            site="site",
            cards=[KEY],
            origin=["fit.shift"],
            novel=["fit.shift"],
            prior=prior,
        )
        prior = formal
        p = {"max_switch_rank": 1, "active_band": [2, 4]}
        if retest:
            p["constraints"] = {"active_scale": [1, 1] if i == 2 else [2, 2]}
        row = {
            "id": key,
            "parent": trials[-1]["id"] if trials else "",
            **({"retest_of": "D1"} if i == 3 else {}),
            "formal": formal,
            "cards": [KEY],
            "site": "site",
            "design": {"cards": [KEY]},
            "operator": {
                "site": "site",
                "prediction": p,
                "unit_links": {KEY: "transferred"},
            },
            "registered_at": f"2026-12-18T00:0{i}:00+00:00",
        }
        save_json(folder / "prediction.json", row)
        candidate = a.copy()
        candidate[:i] = [0.3, 0.7]
        np.savez(folder / "paired.npz", **ref, candidate=candidate)
        geometry = np.ones((4, 2))
        if i == 3:
            geometry[:, 1] = 2
        np.savez(folder / "operator.npz", geometry=geometry)
        actual = measurement_audit(folder)
        row.update(
            forecast=derivation.estimates(root, [r["id"] for r in trials] + [key])[key],
            measured_at=f"2026-12-18T00:0{i}:30+00:00",
            consistency={"observed": actual, "rules": derivation.claims(actual, p)},
        )
        if retest:
            row["consistency"]["implementation"] = equation_checks.evidence(
                formal, p["constraints"], folder, trials[0] if trials else None
            )
        save_json(folder / "result.json", row)
        trials.append(row)
    chosen = trials[0]
    forecasts = derivation.estimates(root, [t["id"] for t in trials])
    selection = {
        "id": "D1",
        "measured": {
            "forecast": forecasts["D1"],
            "program": chosen["formal"]["program"],
            "conditions": chosen["formal"]["conditions"],
            "rules": chosen["consistency"]["rules"],
            "behavior": chosen["consistency"]["observed"],
        },
    }
    if retest:
        selection["measured"]["implementation"] = chosen["consistency"][
            "implementation"
        ]
    save_json(root / "selection.json", selection)
    q = {
        "executable_math": True,
        "trials": trials,
        "forecasts": forecasts,
        "selection": selection,
    }
    snapshot = derivation.freeze(root, q)
    b = {
        "inquiry": q,
        "prospective": snapshot,
        "metric": "accuracy",
        "status": "frozen",
        "frozen_at": "2026-12-18T00:03:55+00:00",
    }
    save_json(f / "registration.json", {"benchmark": b})
    np.savez(f / "raw.npz", truth=y, baseline=a, candidate=a)
    score = {"n": 4, "metric": "accuracy", "delta": 0.0}
    save_json(f / "audit.json", score)
    point = forecasts["D1"]["point"]
    b.update(
        status="scored",
        result=score,
        forecast_review={
            "estimated": point,
            "actual": 0.0,
            "error": -point,
            "inside": True,
        },
    )
    run = {
        "id": RUN,
        "benchmark": b,
        "status": "completed",
        "lookup": [KEY.split("/")],
        "cards": {
            KEY: {
                "index": 0,
                "unit_id": "U-D02-001",
                "method_id": "M-F03-002",
                "relation_id": "R1",
                "relation": "p.1",
            }
        },
        "events": [
            {
                "tool": "benchmark",
                "role": "Host",
                "summary": "Original test · F1",
                "at": "2026-12-18T00:04:00+00:00",
            }
        ],
    }
    ws.save(run)
    return ws


@pytest.mark.parametrize("archive", ["retest"], indirect=True)
def test_retest_replays_target_assertions_but_diffs_against_last_program(archive):
    # D3 restores D1's expression after D2 and repairs D1's four scale violations.
    result = audit.check(archive, RUN)["trials"]["D3"]
    assert result["program"]["changed"] == ["E4"]
    replay = result["implementation"]["retest"]
    assert replay["parent"] == "D1"
    assert replay["checks"][0]["before"] == 4 and replay["checks"][0]["after"] == 0
    prediction = archive.folder(RUN) / "fit_inquiry/D3/prediction.json"
    save_json(prediction, read_json(prediction) | {"retest_of": "D2"})
    with pytest.raises(ValueError, match="mismatched trial archives"):
        audit.check(archive, RUN)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"parent": "D1"}, "chronology"),
        ({"retest_of": "D3"}, "earlier trial"),
        ({"site": "other"}, "same site"),
        ({"operator": {"prediction": {"constraints": {}}}}, "bounds"),
    ],
)
def test_retest_rejects_inconsistent_lineage_or_changed_bounds(change, message):
    spec = {
        "site": "hidden",
        "operator": {"prediction": {"constraints": {}, "max_switch_rank": 2}},
    }
    prior = [dict(spec, id="D1"), dict(spec, id="D2")]
    row = dict(spec, id="D3", parent="D2", retest_of="D1")
    with pytest.raises(ValueError, match=message):
        audit._implementation_parent(row | change, prior)


def test_audits_the_final_common_correction_without_importing_programs(
    archive, tmp_path, monkeypatch
):
    def fail(*args, **kwargs):
        pytest.fail("Unexpected use of production computation")

    monkeypatch.setattr(derivation, "record", fail)
    monkeypatch.setattr(fit_forecast, "forecast", fail)
    out = tmp_path / "audit.json"
    monkeypatch.setenv("AUTOREREP_HOME", str(archive.home))
    monkeypatch.setattr(sys, "argv", ["audit_prospective", RUN, "--output", str(out)])
    audit.main()
    report = read_json(out)
    assert (
        report["selected"] == "D1" and report["trials"]["D1"]["forecast"]["tried"] == 2
    )
    assert report["review"]["error"] == pytest.approx(-1 / 5.5)
    assert report["absolute_error"]["raw"] == 0.25 and not report["same_direction"]
    assert report["trials"]["D1"]["rules"][0]["verdict"] == "contradicted"
    assert report["trials"]["D2"]["program"]["changed"] == ["E4"]
    with pytest.raises(FileExistsError):
        audit.main()


@pytest.mark.parametrize(
    "fault", ["time", "write_order", "score", "unit", "code", "pairs", "rule"]
)
def test_rejects_corrupted_archives(archive, fault):
    ws = archive
    run = ws.load(RUN)
    folder = ws.folder(RUN) / "fit_inquiry" / "D1"
    if fault == "time":
        run["events"][0]["at"] = "2026-12-18T00:02:45+00:00"
    elif fault == "write_order":
        os.utime(folder.parent / "prospective.json", (100, 100))
    elif fault == "score":
        run["benchmark"]["forecast_review"]["error"] = 0.0
    elif fault == "unit":
        run["lookup"][0][1] = "M-F01-009"
    elif fault == "code":
        src = folder / "candidate.py"
        src.write_text(src.read_text().replace("h > 0", "h < 0"))
    elif fault == "pairs":
        with np.load(folder / "paired.npz") as p:
            pairs = dict(p)
        np.savez(folder / "paired.npz", **(pairs | {"truth": 1 - pairs["truth"]}))
    else:
        np.savez(folder / "operator.npz", geometry=np.zeros((4, 2)))
    ws.save(run)
    with pytest.raises(ValueError):
        audit.check(ws, RUN)


@pytest.mark.parametrize(
    "fault",
    ["conditions", "expression", "binding", "novel", "tried", "interval", "confidence"],
)
def test_rejects_coordinated_edits_even_if_all_json_copies_match(archive, fault):
    # Replace every occurrence in all JSON archives. Preserve write chronology.
    folder = archive.folder(RUN)
    for path in folder.rglob("*.json"):

        def corrupt(v):
            if isinstance(v, dict):
                if "bindings" in v:
                    if fault == "conditions":
                        v["conditions"] = []
                    if fault == "expression":
                        v["steps"][0]["expression"] = "False"
                    if fault == "binding":
                        v["bindings"][KEY] = "E999"
                    if fault == "novel":
                        v["proposed_contributions"] = ["E999"]
                if "tried" in v:
                    if fault == "tried":
                        v["tried"] = 1
                    if fault == "interval":
                        v["low"] = -1.0
                    if fault == "confidence":
                        v["confidence"] = "unsupported"
                for child in v.values():
                    corrupt(child)
            elif isinstance(v, list):
                for child in v:
                    corrupt(child)

        stat = path.stat()
        data = read_json(path)
        corrupt(data)
        path.write_text(json.dumps(data), encoding="utf8")
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    with pytest.raises(
        ValueError, match="conditions|step|Contribution|original|frozen"
    ):
        audit.check(archive, RUN)
