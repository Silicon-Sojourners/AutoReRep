"""Matched training rows. The full checkpoint may already have memorized each query."""

from types import SimpleNamespace

import numpy as np
import pytest

from autorerep.openlab import (
    benchmark_score,
    fit_measurement,
    inspiration,
    support_contrast,
)


def test_bridge_keeps_full_readout_and_excludes_operator_fit_groups(
    tmp_path, monkeypatch
):
    base = tmp_path
    folder = base / "fit_inquiry/D1"
    for key in [
        "original",
        "explore",
        "private",
        "fit_inquiry/D1/full_train",
        "fit_inquiry/D1/seed-41",
    ]:
        (base / key).mkdir(parents=True)
    (folder / "candidate.py").write_text("pass")
    groups = np.repeat(np.arange(16), 2)
    y = groups % 2
    x = np.arange(len(y))[:, None]
    folds = fit_measurement.fold_plan(y, groups, 17)
    assert folds is not None
    np.savez(base / "explore/fit.npz", X=x, y=y)
    np.save(base / "private/fit_groups.npy", groups)
    np.save(base / "fit_inquiry/folds.npy", folds)
    seeds = [17, 41]
    agent = SimpleNamespace(base=base, s={"seed": 17})
    right = np.eye(2)[y]
    wrong = 1 - right
    for seed in seeds:
        full = right.copy()
        full[:4] = wrong[:4]
        np.savez(
            folder / f"full_train/seed-{seed}.npz",
            truth=y,
            groups=groups,
            baseline=full,
            candidate=right,
        )
        path = folder if seed == 17 else folder / "seed-41"
        np.savez(
            path / "paired.npz",
            truth=y,
            groups=groups,
            folds=folds,
            baseline=wrong,
            candidate=right,
        )

    def heldout(agent, tree, mount, arm, *, replica, fold, probe):
        assert arm == "candidate" and replica in seeds and fold == -1 and probe
        with np.load(mount / "query.npz") as q, np.load(mount / "fit.npz") as f:
            assert q.files == ["X"]
            query = q["X"].ravel()
            fit = f["X"].ravel()
            np.testing.assert_array_equal(f["y"], y[fit])
            assert not np.intersect1d(groups[fit], groups[query]).size
            assert len(query) + len(fit) == len(y)
            return wrong[query], {"replica": replica, "withheld_fold": -1}

    monkeypatch.setattr(benchmark_score, "_run", heldout)
    result = support_contrast.measure(agent, folder, seeds)
    assert result == support_contrast.summarize(folder, seeds)
    assert result["mean"] == -28 / 32
    assert result["support_gap"] == 1.0
    assert result["checkpoint_gap"] == -28 / 32 - 1
    assert result["rows"][0]["lost_fixes"] == 4
    assert result["rows"][0]["baseline_errors"]["fold_only"] == 28
    assert result["rows"][1]["baseline_errors"]["both_wrong"] == 4
    # A group must never straddle fit and query, even after serialization.
    file = folder / "full_train/complement-41.npz"
    np.savez(file, candidate=wrong, folds=folds[::-1])
    with pytest.raises(ValueError, match="must match"):
        support_contrast.summarize(folder, seeds)


def test_full_training_failures_route_method_search():
    signals = list(
        inspiration._signals(
            {
                "profile": {
                    "full_training": {
                        "same_rival": 2,
                        "error_overlap": {"shared": {"fold_only": 4}},
                    }
                },
                "trials": [
                    {
                        "full_training": {"shared_harms": 7},
                        "support_contrast": {"rows": [{"lost_fixes": 3}], "mean": -0.1},
                        "seed_evidence": {
                            "mean": 0.2,
                            "worst": 0.1,
                            "conflicting": 0,
                            "beats_controls": 1,
                            "rows": [{"delta": 0.2}],
                        },
                    }
                ],
            }
        )
    )
    reasons = " ".join(reason for reason, _ in signals)
    assert "correct after full training" in reasons
    assert "lost on every full checkpoint" in reasons
    assert "repairs disappear" in reasons
    assert "gain reverses" in reasons
