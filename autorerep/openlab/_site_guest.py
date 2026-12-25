"""Mounted as /data/arrsite.py in an instrumented experiment, never run on the host."""

import json
import sys
from pathlib import Path

import numpy as np

_cfg = json.loads(Path(__file__).with_name("site.json").read_text("utf8"))
_measurements = {arm: [] for arm in _cfg["arms"]}
_location = None


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    return np.asarray(value, float)


def apply(before, after, arm, readout):
    """Return the intervened activation or its original value in the host's bypass run."""
    global _location
    if arm not in _measurements:
        raise ValueError(f"Instrument only these arms: {list(_measurements)}")
    frame = sys._getframe(1)
    path = Path(frame.f_code.co_filename).resolve().relative_to(Path.cwd().resolve())
    code = readout.__code__
    if (
        path.as_posix() != _cfg["source"]
        or code.co_filename != frame.f_code.co_filename
        or code.co_name != _cfg["readout"]
    ):
        raise ValueError(
            "Apply the operator and define the named readout in the registered source."
        )
    location = (frame.f_lineno, code.co_filename, code.co_firstlineno)
    if _location is not None and location != _location:
        raise ValueError("Use a single call site and the same readout for both arms.")
    _location = location
    torch_tensor = hasattr(before, "detach")
    if torch_tensor:
        x, y = before.detach().float(), after.detach().float()
    else:
        x, y = _array(before), _array(after)
    if not x.shape or x.shape != y.shape:
        raise ValueError(
            "Before and after must have the same leading sample axis and shape."
        )
    a, b = _array(readout(before)), _array(readout(after))
    if a.shape != (len(x),) or b.shape != a.shape:
        raise ValueError(
            "The registered readout must return one scalar per example [N]."
        )

    # Only move per-example scalars, not the full activations, across devices.
    def magnitude(values):
        matrix = values.reshape(len(x), -1)
        if torch_tensor:
            return _array(matrix.square().mean(dim=1).sqrt())
        return np.sqrt(np.mean(np.square(matrix), axis=1))

    rms, size = magnitude(y - x), magnitude(x)
    _measurements[arm].append(np.column_stack((a, b, rms, size)))
    return before if _cfg["bypass"] else after


def save(**predictions):
    """Use instead of np.savez. Order matters for independent pairing checks."""
    if not all(_measurements.values()):
        raise ValueError("Both registered arms must exercise the live site.")
    left, right = [np.concatenate(chunks) for chunks in _measurements.values()]
    if _cfg["arms"][0] == "candidate":
        predictions.update(candidate_signal=left[:, 1], control_signal=right[:, 1])
    np.savez(
        "predictions.npz",
        **predictions,
        site_trace=np.column_stack((left, right, np.full(len(left), _location[0]))),
    )
