"""Run an untouched pretrained predictor as a blinded reference in the same sandbox."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import repoaudit, repoexec, repojudge, taskmetrics

REFERENCE = """python - <<'PY'
import numpy as np, torch, pretrained
torch.manual_seed(17)
model = pretrained.load_model(device='cuda' if torch.cuda.is_available() else 'cpu')
X = np.load('/data/query.npz', allow_pickle=False)['X']
with torch.no_grad():
    pred = pretrained.predict(model, X)
np.savez('predictions.npz',baseline=pred)
PY"""


def predict(original, mount, resources):
    """No ground truth, modified files, cached predictions or code from the candidate."""
    with TemporaryDirectory(dir=original.parent) as name:
        output = Path(name) / "reference.npz"
        result = repoexec.run(
            original,
            REFERENCE,
            resources,
            readonly={"data": mount},
            prediction_file=output,
        )
        if (
            result["returncode"]
            or not result.get("checkpoint_loaded")
            or (resources["gpu"] and not result.get("peak_mb"))
        ):
            raise ValueError(
                "Original checkpoint inference failed. " + result["output"][-1000:]
            )
        return repojudge._arrays(output, measurements={"baseline"})["baseline"], result


def fit_reference(base, resources, metric):
    data = repojudge._arrays(base / "explore" / "fit.npz")
    with TemporaryDirectory(dir=base) as tmp:
        mount = Path(tmp)
        np.savez(mount / "query.npz", X=data["X"])
        pred, telemetry = predict(base / "original", mount, resources)
    truth = data["y"]
    if metric == "miou" and truth.ndim == 4:
        pred, truth = pred[:, 0], truth[:, 0]
    task = (
        "regression"
        if "rmse" in repoaudit.guards(metric, truth)
        else repoaudit._TASK[metric]
    )
    scores = taskmetrics.evaluate(task, pred, truth)
    # Keep image baselines accessible even before the first hypothesis is tested.
    # A fit replay has no registered comparison or intervention status.
    samples = metric in {"miou", "accuracy"} and data["X"].ndim in (3, 4)
    if samples or metric == "accuracy":
        np.savez(base / "fit_baseline.npz", baseline=pred, truth=truth)
    return {
        **({"samples": True} if samples else {}),
        "metric": metric,
        "value": scores[metric],
        "scores": scores,
        "n": len(pred),
        "parameters": telemetry["loaded_parameters"],
        "device": telemetry["device"],
        "peak_mb": telemetry["peak_mb"],
        "executed_files": telemetry["executed_files"],
        "scope": "Unmodified checkpoint on fit data only. No claim of generalization.",
    }


def compare_baseline(original, mount, resources, submitted):
    # Blind the reference implementation, including for the final target.
    with TemporaryDirectory(dir=original.parent) as name:
        folder = Path(name)
        from shutil import copyfile

        copyfile(mount / "query.npz", folder / "query.npz")
        ref, _ = predict(original, folder, resources)
    if ref.shape != submitted.shape or not np.allclose(
        ref, submitted, rtol=1e-5, atol=1e-6
    ):
        raise ValueError(
            "Baseline differs from the unmodified pretrained predictor. Use its original preprocessing and default inference path."
        )
    return ref, float(np.max(np.abs(submitted - ref)))
