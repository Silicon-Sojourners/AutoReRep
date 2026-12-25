"""Build a general, offline-at-runtime scientific repository workspace."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from autorerep.openlab.sandbox import TORCH_IMAGE, local_endpoint

IMAGE = "autorerep-project:local"
PACKAGES = "pandas==2.3.3 matplotlib==3.10.8 tqdm==4.67.1 pillow==11.3.0 einops==0.8.1 torchvision==0.21.0 opencv-python-headless==4.13.0.92 pyyaml==6.0.3 transformers==4.40.2 safetensors==0.5.3"


def main():
    with TemporaryDirectory() as temp:
        recipe = f"""FROM {TORCH_IMAGE}
USER root
RUN python -m pip install --only-binary=:all: --disable-pip-version-check --no-cache-dir {PACKAGES}
ENV MPLCONFIGDIR=/tmp/mpl HOME=/tmp TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
USER 65534:65534
RUN python -c 'import torch,torchvision,einops,pandas,cv2,matplotlib,tqdm'
"""
        Path(temp, "Dockerfile").write_text(recipe, encoding="utf8", newline="\n")
        subprocess.run(
            ["docker", "--host", local_endpoint(), "build", "-t", IMAGE, temp],
            check=True,
        )


if __name__ == "__main__":
    main()
