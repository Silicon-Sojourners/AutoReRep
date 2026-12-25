"""Exercise actual scoring source with a shape-sensitive predictor and a coupling violation."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from autorerep.openlab import benchmark_score, repojudge


def run(tmp_path, monkeypatch, fixed, probe=True, coupled=False, controls=False):
    monkeypatch.chdir(tmp_path)
    model = SimpleNamespace(
        eval=lambda: None, named_parameters=list, named_buffers=list
    )
    batches = []
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: False),
            manual_seed=lambda seed: None,
            no_grad=nullcontext,
        ),
    )

    def predict(net, x):
        batches.append(x.copy())
        p = (x[:, 0] + len(x) + (x.mean() if coupled else 0)) / 20
        return np.column_stack((1 - p, p))

    def intervention(*args, **kwargs):
        def operate(x, *args, neighbors=None, shift=0):
            if neighbors is not None:
                assert np.array_equal(np.asarray(neighbors), x[:, 0])
            return predict(model, x), np.ones((len(x), 2))

        return operate

    monkeypatch.setitem(
        sys.modules,
        "pretrained",
        SimpleNamespace(load_model=lambda **kwargs: model, predict=predict),
    )
    monkeypatch.setitem(sys.modules, "candidate", SimpleNamespace())
    np.savez("query.npz", X=np.arange(7)[:, None])
    np.savez("fit.npz", X=np.arange(8)[:, None], y=np.arange(8))
    env = {
        "ARM": "candidate" if controls else "baseline",
        "BATCH": 4,
        "SEED": 17,
        "CHECK": probe,
        "PROBES": controls,
        "FIXED": fixed,
        "SITE": "hidden",
        "ANCHORS": list(range(7)) if controls else None,
        "intervention": intervention,
    }
    exec(benchmark_score._RUN.replace("/data/", ""), env)  # noqa: S102 - trusted host constant, test doubles only
    with np.load("predictions.npz") as archive:
        return dict(archive), batches


def test_shape_stabilization_preserves_deletion_and_all_four_pressure_arms(
    tmp_path, monkeypatch
):
    r, rows = run(tmp_path, monkeypatch, True, controls=True)
    assert all(len(x) == 4 for x in rows)
    assert all(len(v) == (6 if k == "reordered" else 7) for k, v in r.items())
    assert set(r) >= {"inward_edit", "inward_base", "outward_edit", "outward_base"}
    assert 6 not in np.concatenate(rows[-2:])
    repojudge.check_order("candidate", r["candidate"][::-1][1:], r["reordered"])


def test_original_tolerance_catches_coupling_even_with_padding(tmp_path, monkeypatch):
    for fixed, coupled in ((False, False), (True, True)):
        r, _ = run(tmp_path, monkeypatch, fixed, coupled=coupled)
        with pytest.raises(ValueError, match="reorder/delete"):
            repojudge.check_order("baseline", r["baseline"][::-1][1:], r["reordered"])


def test_scoring_keeps_the_unpadded_last_batch(tmp_path, monkeypatch):
    r, rows = run(tmp_path, monkeypatch, False, probe=False)
    assert [len(x) for x in rows] == [4, 3]
    assert set(r) == {"baseline"} and len(r["baseline"]) == 7
