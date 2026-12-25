"""Local material initialization and read-only views of diagnostic tensors."""
from pathlib import Path

from ..experiments.data import prepare
from .imports import inspect_code, read_weights


def initialize(root: Path, dataset: str, seed=None, *, npz_path=None, model_path=None, code_path=None):
    """Bind the declared architecture and parameters once before the research graph starts."""
    code = inspect_code(code_path) if code_path else None
    weights = read_weights(model_path) if model_path else None
    return prepare(root, dataset, seed, npz_path=npz_path, weights=weights, code=code)


def visual_data(root: Path, experiment: dict | None = None):
    from .views import diagnostic_view
    return diagnostic_view(Path(root), experiment)
