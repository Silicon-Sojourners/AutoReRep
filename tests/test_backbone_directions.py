"""Exploration-only access to anonymous, development-fold reference predictions."""

from types import SimpleNamespace

import numpy as np
import pytest

from autorerep.openlab import fit_inquiry, inspiration
from autorerep.openlab.error_geometry import analyze


def setup_panel(tmp_path):
    fit = tmp_path / "explore"
    private = tmp_path / "private"
    host = tmp_path / "fit_inquiry"
    for path in (fit, private, host):
        path.mkdir()
    y = np.tile([0, 1, 1, 0, 0, 1], 4)
    groups = np.arange(len(y))
    folds = np.repeat(np.arange(4), 6)
    x = np.eye(2, dtype=np.float32)[y] + 0.01 * np.random.default_rng(72).normal(
        size=(len(y), 2)
    )
    np.savez(fit / "fit.npz", X=x, y=y)
    np.save(private / "fit_groups.npy", groups)
    np.save(host / "folds.npy", folds)
    p = 0.8 * np.eye(2)[y] + 0.1
    np.savez(host / "layer1.npz", vectors=x, original=p)
    refs = []
    for idx, tag in enumerate(("reference", "reference-41")):
        ref = host / tag
        ref.mkdir()
        pred = p.copy()
        pred[::6] = pred[::6, ::-1]
        if idx:
            pred[-1] = pred[-1, ::-1]
        refs.append(pred)
        np.savez(ref / "paired.npz", truth=y, groups=groups, folds=folds, baseline=pred)
    stats = analyze(y, np.stack(refs), x, folds, groups, seeds=[17, 41])
    state = {
        "source_protocol": {
            "backbone": {"entry": "entry", "frozen_modules": ["entry", "tower"]}
        },
        "benchmark": {
            "inquiry": {
                "profile": {"layer_id": 1, "error_geometry": stats},
                "development_seeds": [17, 41],
                "executable_math": True,
            }
        },
    }
    return SimpleNamespace(base=tmp_path, s=state), np.stack(refs)


def test_development_predictions_and_full_fit_are_distinct(tmp_path):
    agent, refs = setup_panel(tmp_path)
    data, summary = fit_inquiry.development_observation(agent)
    assert data.parent == tmp_path / "fit_inquiry"
    assert {p.name for p in (tmp_path / "explore").iterdir()} == {"fit.npz"}
    with np.load(data) as f:
        assert set(f.files) == {"probabilities", "folds", "seeds"}
        np.testing.assert_array_equal(f["probabilities"], refs)
        np.testing.assert_array_equal(f["seeds"], [17, 41])
    assert [
        row["distant"]["errors"] + row["nearer"]["errors"]
        for row in summary["observations"]
    ] == [4, 5]
    assert fit_inquiry.development_observation(agent) == (data, summary)
    signals = list(inspiration._signals(agent.s["benchmark"]["inquiry"]))
    assert any("4/4 persistent errors" in reason for reason, _ in signals)


def test_foreign_rows_or_label_fitted_features_cannot_supply_transfer_estimates(
    tmp_path,
):
    agent, _ = setup_panel(tmp_path)
    panel = agent.s["benchmark"]["inquiry"]
    panel["profile"]["error_geometry"]["representation"] = "descriptive"
    assert fit_inquiry.development_observation(agent) is None
    panel["profile"]["error_geometry"]["representation"] = "fixed"
    path = tmp_path / "fit_inquiry/reference-41/paired.npz"
    with np.load(path) as f:
        data = dict(f)
    data["groups"] = data["groups"][::-1]
    np.savez(path, **data)
    with pytest.raises(ValueError, match="alignment"):
        fit_inquiry.development_observation(agent)
    assert not (tmp_path / "fit_inquiry/development.npz").exists()


def test_backbone_routes_exclude_output_and_lookalikes(tmp_path):
    agent, _ = setup_panel(tmp_path)
    for site in (
        "",
        "readout",
        "<root>",
        "output probabilities",
        "tower_copy",
        "entry2.net",
    ):
        with pytest.raises(ValueError, match="hidden"):
            fit_inquiry._backbone_site(agent.s, site)
    assert fit_inquiry._backbone_site(agent.s, "auto") == "entry"
    assert fit_inquiry._backbone_site(agent.s, "tower.layer") == "tower.layer"
    assert fit_inquiry._backbone_site({}, "auto") == "auto"


def test_route_card_does_not_invent_inactive_tools_or_choose_a_method():
    from autorerep.openlab.benchmark import route_card

    state = {
        "stage": "Exploration",
        "events": [{"tool": "ground"}] + [{"tool": "shell"}] * 5,
        "benchmark": {"inquiry": {"profile": {"command_id": 7}, "trials": []}},
    }
    assert route_card(state, ["shell"]) == {}
    prompt = route_card(state, ["shell", "hypothesize", "read_units"])
    assert prompt["host_actions"] == ["hypothesize"]
    assert prompt["inspection_id"] == 7 and "reflection" in prompt
    state["events"].append({"tool": "hypothesize"})
    state["stage"] = "Method Router"
    prompt = route_card(state, ["read_units", "search_units", "plan_comparison"])
    assert prompt["host_actions"] == ["read_units", "search_units"]
    assert prompt["shell_calls_since_transition"] == 0


def test_notebook_keeps_live_file_contents_and_host_error_without_stale_actions():
    from autorerep.openlab.benchmark import notebook_observations

    read = {"name": "read_file", "id": "1"}
    failed = {"name": "diagnose_operator", "id": "3"}
    tools = ["plan", "read_file", "diagnose_operator", "select_candidate"]
    turns = [{"calls": [read, {"name": "shell"}, failed, {"name": "select_candidate"}],
              "results": ["code", "old", "missing transfer", "selected"]}]
    assert notebook_observations(turns, tools) == [
        {"calls": [read, failed], "results": ["code", "missing transfer"]}
    ]
    assert len(turns[0]["calls"]) == 4
    assert notebook_observations(turns, ["interpret_diagnostic"]) == []
    assert notebook_observations(turns + [{"note": "later"}]*5, tools) == []


def test_cosines_separate_site_from_classifier_and_dot_from_direction():
    from autorerep.openlab.error_geometry import compare_spaces

    x = np.array([[1, 0], [1, 0.01], [1, 0.01], [0, 0]], float)
    w = np.array([[3, 0], [2, 2], [0, 0]], float)
    d = compare_spaces(
        np.array([0, 1, 1, 2]), x, np.arange(4), w, [{"truth": 0, "rival": 2}]
    )
    assert d["max_center_cosine"] > 0.999
    assert d["max_readout_cosine"] == pytest.approx(1 / np.sqrt(2))
    assert d["examples"][0]["readout_raw_dot"] == 6
    assert d["examples"][1]["readout_row_cosine"] is None
    w = np.eye(132)
    w[131] = w[129]
    d = compare_spaces(np.arange(132), w, np.arange(132), w, [])
    assert d["examples"][0]["classes"] == [129, 131]
