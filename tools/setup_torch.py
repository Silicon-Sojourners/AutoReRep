"""Build the isolated neural experiment runtime after python -m tools.setup_openlab.

No run directory or user files enter the build context. With --from-image, the
supplied trusted local image must contain CPython 3.12 PyTorch CUDA wheels.
"""

import argparse
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from autorerep.openlab.sandbox import IMAGE, TORCH_IMAGE, local_endpoint

OFFLINE = """RUN --network=none --mount=type=bind,from=deps,source=/usr/local/lib/python3.12/site-packages,target=/deps python - <<'PY'
from pathlib import Path
import shutil
out=Path("/usr/local/lib/python3.12/site-packages")
packages="torch torchgen functorch triton nvidia cusparselt sympy mpmath filelock networkx jinja2 markupsafe fsspec typing_extensions setuptools".split()
for path in Path("/deps").iterdir():
    if path.name in packages or path.name=="typing_extensions.py" or (
       path.name.endswith(".dist-info") and (path.name.startswith("nvidia_") or path.name.lower().split("-")[0] in packages)
    ):
        target=out/path.name
        if path.is_dir():
            shutil.copytree(path,target,symlinks=True,dirs_exist_ok=True)
        else:
            shutil.copy2(path,target)
PY
"""
ONLINE = """RUN python -m pip install --disable-pip-version-check --no-cache-dir --only-binary=:all: --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-image", help="Reuse torch wheels from a trusted local image")
    args = parser.parse_args()
    docker = ["docker", "--host", local_endpoint()]
    subprocess.run([*docker, "image", "inspect", IMAGE], stdout=subprocess.DEVNULL, check=True)
    recipe = f"FROM {IMAGE}\nUSER root\n"
    if args.from_image:
        if not re.fullmatch(r"[\w][\w.:/-]*", args.from_image):
            parser.error("Expected a Docker image name")
        subprocess.run(
            [*docker, "image", "inspect", args.from_image], stdout=subprocess.DEVNULL, check=True
        )
        recipe = f"FROM {args.from_image} AS deps\n" + recipe + OFFLINE
    else:
        recipe += ONLINE
    recipe += """
ENV CUBLAS_WORKSPACE_CONFIG=:4096:8 TORCH_HOME=/tmp/torch XDG_CACHE_HOME=/tmp/cache
USER 65534:65534
RUN --network=none python -IB -c "import torch, scipy, sklearn; assert torch.version.cuda; print(torch.__version__)"
"""
    with TemporaryDirectory() as temp:
        (Path(temp) / "Dockerfile").write_text(recipe, encoding="utf8", newline="\n")
        subprocess.run([*docker, "build", "--tag", TORCH_IMAGE, temp], check=True)
    print(f"{TORCH_IMAGE} ready")


if __name__ == "__main__":
    main()
