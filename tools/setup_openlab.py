"""Build the isolated CPU environment once with python -m tools.setup_openlab.

Only the generated Dockerfile and public binary wheels go into the build context.
The local app never builds or pulls an image while running a research task.
"""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from autorerep.openlab.sandbox import IMAGE, local_endpoint, execute, SandboxError

PACKAGES = (
    "numpy==2.5.5",
    "scipy==1.18.1",
    "scikit-learn==1.10.0",
    "threadpoolctl==3.8.0",
    "joblib==1.6.0",
    "narwhals==2.31.0",
    "cloudpickle==3.1.3",
)

DOCKERFILE = r"""FROM python:3.12.15-slim-bookworm
RUN --network=none --mount=type=bind,source=.,target=/wheels \
    python -m pip install --disable-pip-version-check --no-index --no-cache-dir --no-compile /wheels/*.whl && \
    python -c "import numpy, scipy, sklearn; print(numpy.__version__, scipy.__version__, sklearn.__version__)"
# The libraries also ship complete labeled examples, e.g. Iris in SciPy's ARFF
# tests. Keep numerical implementations, hide bundled outcomes from all trials.
RUN --network=none python - <<'PY'
from pathlib import Path
import site
packages = Path(site.getsitepackages()[0])
for library in ("sklearn", "scipy", "numpy"):
    for path in (packages / library).rglob("*"):
        if path.is_file() and ("tests" in path.parts or path.parent == packages/"sklearn/datasets/data") and path.suffix != ".py":
            path.unlink()
PY
ENV OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HOME=/tmp
WORKDIR /tmp
USER 65534:65534
"""


def main():
    docker = ["docker", "--host", local_endpoint()]
    engine = subprocess.check_output(
        [*docker, "info", "--format", "{{.OSType}}/{{.Architecture}}"], timeout=15, text=True
    ).strip()
    arch = {"linux/x86_64": "x86_64", "linux/aarch64": "aarch64"}.get(engine)
    if not arch:
        raise SystemExit("Please use a local Linux Docker engine (x86-64 or ARM64).")
    with TemporaryDirectory() as temp:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "download",
                "--isolated",
                "--disable-pip-version-check",
                "--index-url",
                "https://pypi.org/simple",
                "--only-binary",
                ":all:",
                "--no-deps",
                "--implementation",
                "cp",
                "--python-version",
                "312",
                "--abi",
                "cp312",
                "--platform",
                f"manylinux_2_28_{arch}",
                "--platform",
                f"manylinux_2_27_{arch}",
                "--platform",
                f"manylinux_2_17_{arch}",
                "--dest",
                temp,
                *PACKAGES,
            ],
            check=True,
        )
        (Path(temp) / "Dockerfile").write_text(DOCKERFILE, encoding="utf8", newline="\n")
        subprocess.run([*docker, "build", "--network=none", "--tag", IMAGE, temp], check=True)
    source = (
        "import sklearn, scipy, numpy as np\ndef experiment(data, seed): return {'ok': np.sum(data['x'])}"
    )
    if execute(source, {"x": [2, 3]}, 0)["ok"] != 5:
        raise SystemExit("Unexpected probe result.")
    print(f"{IMAGE} is ready.")


if __name__ == "__main__":
    try:
        main()
    except (SandboxError, subprocess.SubprocessError) as exc:
        raise SystemExit(str(exc)) from None
