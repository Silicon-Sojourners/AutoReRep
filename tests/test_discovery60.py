"""Unknown-parameter fit screens, counterexamples and native integration. CPU only."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from test_native57 import inspect_project, setup
from test_notebook59 import run_record

from autorerep.openlab import discovery as ds
from autorerep.openlab import inquiry, notebook, takeover


def panel(seed, noise_sd=0.12):
    """The generator is only a test fixture. The analyzer receives two arrays."""
    rng = np.random.default_rng(seed)
    groups = int(rng.choice([5, 7, 11]))
    width = int(rng.choice([23, 29, 31, 37, 41]))
    frequency = int(rng.integers(1, width // 2))
    lag = int(rng.choice([-7, -5, -2, 2, 5, 7]))
    step = int(rng.choice([1, groups]))
    y = rng.normal(size=(64, groups, width))
    amp = rng.normal(size=(*y.shape[:2], 1))
    shape = np.sin(
        2 * np.pi * frequency * np.arange(width) / width + rng.uniform(-3, 3)
    )
    noise = rng.normal(size=y.shape) * noise_sd

    def flat(values):
        if step > 1:
            values = values.transpose(0, 2, 1)
        return values.reshape(len(y), -1)

    candidates = {
        "template": amp * shape,
        "quadratic": amp * y**2,
        "lag": amp * (np.roll(y, lag, axis=2) - y),
        "linear": amp * y,
        "white": rng.normal(size=y.shape),
        "irregular": amp * rng.normal(size=width),
    }
    for name, delta in candidates.items():
        screen = ds.paired_structure(flat(y + delta + noise), flat(y), seed=seed + 17)
        winner = screen["candidates"][0]
        if name == "white":
            success = screen["status"] == "unresolved"
        else:
            success = (
                winner["kind"] == ("template" if name == "irregular" else name)
                and winner["clue"]
                and winner["width"] == width
                and winner["step"] == step
            )
            if name == "template":
                success = success and winner["peak_bin"] == frequency
            if name == "lag":
                success = success and winner["lag"] == lag
        yield name, success


def test_randomized_undisclosed_axes_frequencies_and_lags():
    tally = {}
    for seed in range(1940, 1952):
        for name, success in panel(seed):
            tally[name] = tally.get(name, 0) + int(success)
    print("12 trials per family", tally)
    assert all(k == 12 for k in tally.values())


def test_heavy_noise_does_not_force_a_positive_diagnosis():
    for noise_sd in (1.0, 4.0):
        tally = {}
        for seed in range(5050, 5074):
            for name, success in panel(seed, noise_sd):
                tally[name] = tally.get(name, 0) + int(success)
        print("24 trials per family, noise", noise_sd, tally)
        assert len(tally) == 6
        assert tally["white"] >= 23
        if noise_sd == 1:
            assert all(k >= 22 for k in tally.values())


def test_predictor_cannot_use_the_missing_coordinate():
    r = np.random.default_rng(9)
    d = r.normal(size=(6, 4, 8))
    basis = r.normal(size=d.shape)
    pred, _ = ds._predict_missing(d, basis)
    for i in range(8):
        indices = np.arange(8) != i
        amplitude = (d[..., indices] * basis[..., indices]).sum(-1) / (
            basis[..., indices] ** 2
        ).sum(-1)
        np.testing.assert_allclose(amplitude * basis[..., i], pred[..., i], atol=1e-12)
    v = np.eye(8)[0]
    pred, _ = ds._predict_missing(d, v)
    assert not pred.any()


def test_structure_is_not_evidence_for_a_deployable_correction():
    y = np.random.default_rng(21).normal(size=(64, 37))
    _first, second = np.array_split(np.random.default_rng(1).permutation(64), 2)
    x = 1.4 * y
    before = ds.paired_structure(x, y, seed=1)
    x[second] = 0.6 * y[second]
    after = ds.paired_structure(x, y, seed=1)
    assert after["candidates"][0]["kind"] == "linear"
    assert before["candidates"][0]["gain"] == after["candidates"][0]["gain"] == 1
    pre = {c["kind"]: c for c in before["candidates"]}
    for c in after["candidates"]:
        ref = pre[c["kind"]]
        if c["kind"] == "fixed":
            continue
        assert ref["input_only"]["weight"] == c["input_only"]["weight"]
        for k in ("width", "step", "peak_bin", "lag"):
            assert c.get(k) == ref.get(k)
    assert before["candidates"][0]["input_only"]["mse_gain"] > 0
    assert after["candidates"][0]["input_only"]["mse_gain"] < 0
    json.dumps(after, allow_nan=False)


def test_few_recurrent_spikes_have_distinct_support():
    rng = np.random.default_rng(4)
    y = rng.normal(size=(64, 500))
    d = 0.05 * rng.normal(size=y.shape)
    d[:, [2, 5, 7, 20, 90]] += rng.choice([-5.0, 5.0], size=(64, 5))
    result = ds.paired_structure(y + d, y)
    assert result["tail"]["clue"]
    assert result["tail"]["same_support"] == 1
    assert result["tail"]["chance"] == 0.01


@pytest.mark.parametrize("size,expected", [(3, "insufficient"), (30, "no_discrepancy")])
def test_empty_evidence(size, expected):
    x = np.ones((size, 10))
    assert ds.paired_structure(x, x)["status"] == expected


def test_overconfidence_and_offsets_have_different_consequences():
    rng = np.random.default_rng(13)
    truth = rng.normal(size=(6000, 6))
    labels = (truth + rng.gumbel(size=truth.shape)).argmax(1)
    study = ds.classify_logits(truth * 4, labels)
    assert study["inverse_temperature"] == pytest.approx(0.25, abs=0.025)
    scores = study["log_loss_contrasts"]
    assert scores["scale"]["loss"] == "lower"
    assert scores["opposite_scale"]["loss"] == "higher"
    assert scores["scale_vs_shift"]["loss"] == "lower"
    distorted = truth.copy()
    distorted[:, 3] += 2
    biased = ds.classify_logits(distorted, labels)
    assert biased["largest_pred_minus_label_mass"][0][0] == 3
    assert biased["log_loss_contrasts"]["class_shift"]["loss"] == "lower"
    assert biased["log_loss_contrasts"]["scale_vs_shift"]["loss"] == "higher"
    assert biased == ds.classify_logits(
        distorted + np.arange(len(labels))[:, None], labels
    )
    json.dumps(biased, allow_nan=False)


def test_logit_calibration_cannot_see_second_half_labels():
    rng = np.random.default_rng(12)
    z = rng.normal(size=(256, 3))
    y = z.argmax(1)
    old = ds.classify_logits(z, y, seed=11)
    _, second = np.array_split(np.random.default_rng(11).permutation(len(z)), 2)
    y[second] = (y[second] + 1) % 3
    new = ds.classify_logits(z, y, seed=11)
    assert old["inverse_temperature"] == new["inverse_temperature"] and new["boundary"]
    assert new["log_loss_contrasts"]["scale"]["loss"] == "higher"
    assert ds.classify_logits(z[:2], y[:2])["status"] == "insufficient"
    with pytest.raises(ValueError):
        ds.classify_logits(z, np.full(len(z), 3))
    tied = ds.classify_logits(np.ones_like(z), y)
    assert tied["log_loss_contrasts"]["scale"]["loss"] == "unclear"


def test_native_classification_exposes_only_the_inner_training_prefix(tmp_path):
    run, bridge = setup(tmp_path)
    trace = takeover._read_json(inspect_project(tmp_path, run, bridge)["trace"])
    fit = trace["fit_signals"]
    study = fit["discovery"]
    assert study["rows"] == fit["rows"] == 10
    assert study["fit_split"] == [5, 5]
    assert study["mean_log_loss"] == pytest.approx(fit["loss"])
    assert inquiry.facts(fit)[-2:] == study["facts"]
    assert all(
        k not in study for k in ("logits", "labels", "X_eval", "inputs", "samples")
    )


def test_investigator_reads_the_observations_before_diagnosis(tmp_path, monkeypatch):
    run = run_record()
    z = np.random.default_rng(35).normal(size=(30, 2))
    study = ds.classify_logits(z, z.argmax(1))
    run["card"].update(task="classification", metrics=["log_loss"])
    run["lab"]["takeover"]["fit_signals"]["discovery"] = study
    run["question"] = "minimize log_loss"
    seen = []

    def ask(agent, run, stage, prompt, data, schema, validate):
        seen.append(stage)
        assert (
            data["mechanism_screen"]["inverse_temperature"]
            == study["inverse_temperature"]
        )
        assert study["facts"][0] in data["observations"].values()
        if stage == "inspect_signal":
            return notebook.Inspection(question="check", site="mix", code="")
        if stage == "diagnose":
            n = len(data["observations"])
            return notebook.Agenda(
                hypotheses=[
                    notebook.Hypothesis(
                        claim="test",
                        alternative="other",
                        site="mix",
                        prediction="lower",
                        falsifier="higher",
                        evidence=[n - 2, n - 1],
                    )
                ],
                queries=["scores"],
            )
        return notebook.Move(
            tool="diagnosis", hypothesis=1, question="no definitive evidence"
        )

    def references(kb, queries, units, methods, options, anchor):
        units["a"] = {"title": "unit"}
        methods["b"] = {"title": "method"}
        options.append(["a", "b"])
        return []

    monkeypatch.setattr(notebook, "ask", ask)
    monkeypatch.setattr(notebook, "references", references)
    monkeypatch.setattr(takeover, "observe_fit", lambda *args: {"values": {"other": 1}})
    plan, _ = notebook.investigate(
        SimpleNamespace(kb=None), run, tmp_path, dict, lambda: None, lambda: False
    )
    assert seen[:2] == ["inspect_signal", "diagnose"]
    assert plan["inquiry"]["evidence"] == study["facts"]


def test_native_pairs_use_real_training_supervision_and_ignore_inner_validation(
    tmp_path,
):
    from test_signals58 import BINDING, PROJECT

    run, bridge = setup(tmp_path, PROJECT)
    bridge.update(
        source=BINDING,
        inner=2,
        entry="project.train",
        model_class="Mapper",
        batch_size=11,
        shuffle=False,
        objective="mse",
        reconstruct_input=False,
    )
    run["card"].update(task="restoration", n_features=12, n_classes=0, epochs=1)
    x = np.random.default_rng(38).choice([-1.0, 1.0], size=(13, 12))
    y = 0.5 * x
    x[:2], y[:2] = 1.0e4, -1.0e4
    source = takeover._program(bridge, dict(**takeover._cfg(run, bridge), inspect=True))
    raw = takeover.execute(tmp_path, run, source, {"X_train": x, "y_train": y})
    signals = takeover._read_json(raw["trace"])["fit_signals"]
    expected = ds.paired_structure(x[2:], y[2:], seed=run["seed"])
    actual = signals["discovery"]
    assert actual["rows"] == 11
    assert actual["clues"] == expected["clues"]
    assert actual["candidates"][0]["kind"] == "linear"
    assert actual["candidates"][0]["input_only"]["weight"] == 0.5
    assert actual["candidates"][0]["input_only"]["mse_gain"] == 0.25
