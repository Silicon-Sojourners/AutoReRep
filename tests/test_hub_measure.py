"""Paired host replay. Never execute a candidate or open an unscored target."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from autorerep.local import save_json
from autorerep.openlab import hub_measure, registered, registered_data


def panel(base, y, left, *, metric="mae", groups=None):
    groups = np.arange(len(y)) if groups is None else groups
    x = np.arange(len(y))[:, None]
    raw = base / "private/predictions"
    raw.mkdir(parents=True)
    (base / "explore").mkdir()
    np.savez(base / "explore/fit.npz", X=x, y=y, groups=groups)
    np.save(raw / "reference-fit.npy", left)
    b = {"metric": metric, "higher": metric != "mae", "trials": []}
    agent = SimpleNamespace(base=base, s={"study_results": b})

    def measure(right):
        key = f"D{len(b['trials']) + 1}"
        np.save(raw / f"{key}.npy", right)
        kwargs = {"gallery": y} if metric == "retrieval_map" else {}
        result = registered.metric_module(metric).compare(
            metric, x, y, left, right, groups, final=False, **kwargs
        )
        result.update(n=len(y), n_groups=len(np.unique(groups)), scope="cross_fit")
        t = {"id": key, "result": result}
        b["trials"].append(t)
        return t

    return agent, measure


@pytest.fixture
def forecast(tmp_path):
    y = np.tile([5.0, 4.0, 3.0, 2.0], (36, 1))
    agent, measure = panel(tmp_path, y, y + 2)
    return agent, measure, y


def test_fit_and_contrast_are_paired_and_never_open_target(forecast, monkeypatch):
    agent, measure, y = forecast
    first, second = measure(y + 1), measure(y)
    reads = []
    load = np.load

    def observe(path, *a, **kw):
        reads.append(path.name)
        return load(path, *a, **kw)

    monkeypatch.setattr(np, "load", observe)
    a = hub_measure.assess(agent, first)
    c = hub_measure.contrast(agent, second, first["id"])
    assert a["validity"] == "V" and a["direction"] == 1 and a["level"] == "D"
    assert a["guard_ok"] and a["stable"] and a["wins"] == len(y)
    assert a["fold_gains"] == [1.0] * 3 and a["interval"] == [1.0, 1.0]
    assert c["reference"] == "D1" and c["gain"] == 1.0 and c["baseline"] == 1.0
    assert hub_measure.contrast(agent, first, "D2")["direction"] == -1
    assert hub_measure.assess(agent, second, final=True)["validity"] == "X"
    assert not set(reads) - {"D1.npy", "D2.npy", "fit.npz", "reference-fit.npy"}
    json.dumps([a, c], allow_nan=False)


def test_equal_outputs_do_not_supply_control_or_independent_support(forecast):
    a, measure, y = forecast
    first = measure(y + 2)
    noop = hub_measure.assess(a, first)
    assert noop["identical"] and noop["direction"] == 0 and not noop["stable"]
    second = measure(y + 2)
    for identity in ["D1", "D2", "I1", "D3", None]:
        invalid = hub_measure.contrast(a, first, identity)
        assert invalid["validity"] == "X" and invalid["direction"] is None
    second["id"] = "I1"
    assert hub_measure.assess(a, second)["validity"] == "X"


def test_guard_harm_blocks_positive_mean(forecast):
    a, measure, y = forecast
    r = hub_measure.assess(a, measure(y + [3, 0, 0, 0]))
    assert r["gain"] > 0 and r["interval"][0] > 0
    assert r["guard_ok"] is False and r["level"] is None and not r["stable"]


def test_positive_aggregate_can_disagree_across_folds(forecast):
    a, measure, y = forecast
    p = y.copy()
    _, indices = next(registered.folds("mae", y, np.arange(len(y))))
    p[indices] += 2.1
    r = hub_measure.assess(a, measure(p))
    assert r["interval"][0] > 0 and min(r["fold_gains"]) < 0
    assert not r["stable"] and r["level"] == "D"


def test_uncertainty_and_sample_count_are_preserved(tmp_path):
    y = np.ones((9, 3))
    a, measure = panel(tmp_path, y, y + 1)
    r = hub_measure.assess(a, measure(y))
    assert r["gain"] == 1.0 and r["n_groups"] == 9 and r["validity"] == "U"
    assert r["level"] is r["direction"] is None


@pytest.mark.parametrize("issue", ["score", "group", "guard", "raw", "order", "rows"])
def test_mismatched_receipts_are_invalid(forecast, issue):
    a, measure, y = forecast
    trial = measure(y)
    result = trial["result"]
    raw = a.base / "private/predictions/D1.npy"
    if issue == "score":
        result["baseline"] += 0.001
    elif issue == "group":
        result["n_groups"] += 1
    elif issue == "guard":
        result["details"]["guard_ok"] = False
    elif issue == "raw":
        raw.unlink()
    elif issue == "order":
        np.save(raw, y[:, ::-1])
    else:
        np.save(raw, y[:, :1])
    r = hub_measure.assess(a, trial)
    assert r["validity"] == "X" and r["direction"] is None
    assert not r["stable"]


def test_held_out_replay_requires_frozen_selection_and_fit_scales(
    tmp_path, monkeypatch
):
    y = np.arange(30) % 3
    p = np.eye(3)[y]
    a, measure = panel(tmp_path, y, p[:, ::-1], metric="top1")
    t = measure(p)
    raw = tmp_path / "private/predictions"
    query = y[:21]
    x, groups = np.ones((21, 2)), np.arange(50, 71)
    np.savez(tmp_path / "private/target.npz", X=x, y=query, groups=groups)
    np.save(raw / "I1.npy", p[:21])
    np.save(raw / "reference-target.npy", p[:21, ::-1])
    monkeypatch.setattr(
        registered_data, "_temperature", lambda *_: pytest.fail("refit")
    )
    f = registered_data.compare(
        "top1",
        x,
        query,
        p[:21, ::-1],
        p[:21],
        groups,
        final=True,
        scales=t["result"]["details"]["scales"],
    )
    f.update(scope="target", n=21, n_groups=21)
    a.s["study_results"].update(selected="D1", final=f)
    path = tmp_path / "private/I1.json"
    save_json(path, {"selected": "D2", "result": f})
    assert hub_measure.assess(a, t, final=True)["validity"] == "X"
    save_json(path, {"selected": "D1", "result": f})
    r = hub_measure.assess(a, t, final=True)
    assert r["stable"] and r["n"] == 21 and r["scope"] == "target"
    assert (
        r["level"] == "D" and r["details"]["scales"] == t["result"]["details"]["scales"]
    )
    f["interval"] = [0.0, 0.0]
    save_json(path, {"selected": "D1", "result": f})
    assert hub_measure.assess(a, t, final=True)["validity"] == "X"


def test_retrieval_requires_the_same_held_out_gallery_per_query(tmp_path):
    y = np.arange(18) % 3
    p = np.full((len(y), len(y)), np.nan)
    for train, rows in registered.folds("retrieval_map", y, np.arange(len(y))):
        p[np.ix_(rows, train)] = np.arange(len(train))
    a, measure = panel(tmp_path, y, p, metric="retrieval_map")
    t = measure(np.where(np.isfinite(p), (y[:, None] == y).astype(float), np.nan))
    assert hub_measure.assess(a, t)["direction"] == 1
    p[0, 0] = 1.0
    np.save(tmp_path / "private/predictions/reference-fit.npy", p)
    assert hub_measure.assess(a, t)["validity"] == "X"
