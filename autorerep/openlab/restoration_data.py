"""Original-size flat RGB observations from the released blind Restormer model."""

import subprocess
from pathlib import Path

SIGMAS = (15, 25, 50)

_FORWARD = r"""
from pathlib import Path
import importlib.util
import numpy as np
import cv2
import yaml
import torch
from torch.nn import functional as F
torch.set_num_threads(1)
cv2.setNumThreads(1)
root=Path('/model')
spec=importlib.util.spec_from_file_location('official',root/'arch.py')
arch=importlib.util.module_from_spec(spec)
spec.loader.exec_module(arch)
config=yaml.safe_load((root/'config.yml').read_text())['network_g']
network=getattr(arch,config.pop('type'))(**config)
network.load_state_dict(torch.load(root/'model.pth',map_location='cpu',weights_only=True)['params'],strict=True)
network=network.cuda().eval()
print(torch.cuda.get_device_name(),flush=True)
with torch.inference_mode():
    for part,files in [('fit',sorted(Path('/photos').glob('*.jpg'))),('target',sorted(Path('/kodak').glob('kodim*.png')))]:
        assert len(files)==(128 if part=='fit' else 24)
        for index,path in enumerate(files):
            y=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
            h,w=y.shape[:2]
            levels=(15,25,50) if part=='target' else ((15,25,50)[index%3],)
            for sigma in levels:
                out=Path('/out')/f'{part}-{index:03d}-{sigma}.npz'
                if out.exists(): continue
                torch.cuda.empty_cache()
                x=y.astype(np.float32)/255.
                seed=0 if part=='target' else 272700+index
                x+=np.random.RandomState(seed).normal(0,sigma/255.,x.shape)
                source=torch.from_numpy(x).permute(2,0,1).unsqueeze(0).cuda()
                source=F.pad(source,(0,-w%8,0,-h%8),'reflect')
                result=network(source)[0,:,:h,:w].permute(1,2,0).contiguous().cpu().numpy()
                np.savez('/out/in-progress.npz',x=x,output=result,y=y)
                Path('/out/in-progress.npz').replace(out)
            if index%10==0: print(part,index,torch.cuda.max_memory_allocated()//2**20,flush=True)
"""


def _stage(home: Path):
    source = home / "pretrained-assets/restormer"
    data = home / "opencases/studio27/vision"
    cache = home / "opencases/native28/restormer-observations"
    cache.mkdir(parents=True, exist_ok=True)
    args = [
        "docker",
        "run",
        "--rm",
        "--init",
        "--network",
        "none",
        "--gpus",
        "all",
        "--entrypoint",
        "python",
        "-i",
        "-e",
        "OMP_NUM_THREADS=1",
        "-e",
        "OPENBLAS_NUM_THREADS=1",
    ]
    mounts = {
        "model/arch.py": source / "source/basicsr/models/archs/restormer_arch.py",
        "model/config.yml": source
        / "source/Denoising/Options/GaussianColorDenoising_Restormer.yml",
        "model/model.pth": source / "weights/model.pth",
        "photos": data / "coco128/images/train2017",
        "kodak": data / "kodak",
    }
    for target, path in mounts.items():
        if not path.exists():
            raise FileNotFoundError(path)
        args.extend(["-v", f"{path.resolve()}:/{target}:ro"])
    args.extend(
        ["-v", f"{cache.resolve()}:/out", "autorerep-project:local", "-B", "-u", "-"]
    )
    subprocess.run(args, input=_FORWARD.encode(), check=True)
    return cache


def _entries(root, part):
    files = (
        sorted((root / "kodak").glob("kodim*.png"))
        if part == "target"
        else sorted((root / "coco128/images/train2017").glob("*.jpg"))
    )
    if len(files) != (24 if part == "target" else 128):
        raise ValueError("Incomplete original image corpus.")
    for i, path in enumerate(files):
        key = (
            int(path.stem.removeprefix("kodim"))
            if part == "target"
            else 1_000_000 + int(path.stem)
        )
        for sigma in SIGMAS if part == "target" else (SIGMAS[i % 3],):
            yield key, f"{part}-{i:03d}-{sigma}.npz"


def _pack(cache, entries, path, pixels):
    import numpy as np

    x = np.zeros((len(entries), 1 + pixels, 6), np.float32)
    truth = np.zeros((len(entries), pixels, 3), np.uint8)
    for i, (_, file) in enumerate(entries):
        with np.load(cache / file, allow_pickle=False) as record:
            noisy, output, y = (record[k] for k in ("x", "output", "y"))
        h, w, c = y.shape
        if (
            c != 3
            or h * w > pixels
            or noisy.shape != output.shape
            or noisy.shape != y.shape
            or not np.isfinite(noisy).all()
            or not np.isfinite(output).all()
            or y.dtype != np.uint8
            or noisy.dtype != np.float32
            or output.dtype != np.float32
        ):
            raise ValueError("Invalid native observation.")
        x[i, 0, :2] = [h, w]
        x[i, 1 : 1 + h * w, :3] = noisy.reshape(-1, 3)
        x[i, 1 : 1 + h * w, 3:] = output.reshape(-1, 3)
        truth[i, : h * w] = y.reshape(-1, 3)
        restored = x[i, 1 : 1 + h * w, 3:].reshape(h, w, 3)
        if not np.array_equal(
            np.rint(np.clip(output, 0, 1) * 255), np.rint(np.clip(restored, 0, 1) * 255)
        ):
            raise ValueError("The baseline quantization changed.")
    tmp = path.with_suffix(".writing.npz")
    np.savez_compressed(
        tmp, X=x, y=truth, groups=np.array([i for i, _ in entries], np.int64)
    )
    tmp.replace(path)


def prepare(slug: str, home: Path, dest: Path):
    import json

    if slug != "restormer":
        raise ValueError(slug)
    home, dest = Path(home), Path(dest)
    root = home / "opencases/studio27/vision"
    source = dest / "source"
    source.mkdir(parents=True, exist_ok=True)
    cache = home / "opencases/native28/restormer-observations"
    for part in ("fit", "target"):
        path = dest / f"{part}.npz"
        if path.exists():
            continue
        entries = list(_entries(root, part))
        if any(not (cache / file).exists() for _, file in entries):
            _stage(home)
        _pack(cache, entries, path, 408320)
    import numpy as np

    with (
        np.load(dest / "fit.npz", allow_pickle=False) as a,
        np.load(dest / "target.npz", allow_pickle=False) as b,
    ):
        fit, target = a["groups"], b["groups"]
        ids, counts = np.unique(target, return_counts=True)
        if (
            len(fit) != 128
            or len(np.unique(fit)) != 128
            or len(ids) != 24
            or not np.all(counts == 3)
            or np.intersect1d(fit, target).size
        ):
            raise ValueError("Incorrect or overlapping photograph identities.")
    note = """Frozen Restormer blind Gaussian RGB denoiser, author weights and native FP32 evaluation. The auxiliary training observations use all 128 COCO128 photos, one noise draw per image with cyclic sigma 15,25,50 and seeds 272700+i in filename order. Training group numbers equal 1000000 plus the source COCO image ID. The complete Kodak24 evaluation uses 24 original photographs, each at sigma 15,25,50 and the author's legacy NumPy seed 0 reset per input. Three rows for one original photograph share their group.
X and Q are float32 [images,408321,6]. The first row starts with height H and width W. The next H*W rows are row-major RGB pixels [noisy R,G,B, original model R,G,B] on nominal unit scale, both unclipped. Remaining rows are zero padding. y is uint8 [images,408320,3], row-major clean RGB on [0,255], with no header. Predictions are [images,408320,3] in the model's unit scale. Only original pixels count. Each output is clipped to [0,1], rounded to 8-bit with ties to even and compared by RGB PSNR in dB. The primary score is the arithmetic mean over all image/noise pairs."""
    (source / "pretrained.py").write_text(
        '"""' + note + '"""\n\n\ndef baseline(X, y, Q):\n    return Q[:, 1:, 3:]\n',
        encoding="utf8",
    )
    info = {
        "title": "Restormer · Kodak24",
        "model": "Restormer",
        "dataset": "Kodak24",
        "metric": "psnr",
        "data_note": note,
        "goal": "Improve mean RGB denoising PSNR.",
        "unit": "dB",
        "higher": True,
        "fit_count": 128,
        "target_count": 72,
    }
    (dest / "descriptor.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf8"
    )
    return info


def sample(slug, home, X, y, baseline, candidate, groups, index):
    from io import BytesIO

    from PIL import Image, ImageDraw, ImageFont, ImageOps

    from .restoration_metric import quantize

    h, w = X[index, 0, :2].astype(int)
    n = h * w
    images = [
        quantize(part[index, :n]).reshape(h, w, 3) for part in (baseline, candidate)
    ]
    images.append(y[index, :n].reshape(h, w, 3))
    canvas = Image.new("RGB", (1544, 616), "#f4f7fc")
    pen = ImageDraw.Draw(canvas)
    for i, rgb in enumerate(images):
        title = ("Original model", "Intervention", "Ground truth")[i]
        color = ("#3864bc", "#007c86", "#224966")[i]
        left = 16 + i * 510
        pen.text((left, 10), title, font=ImageFont.load_default(size=19), fill=color)
        image = Image.fromarray(rgb)
        tile = ImageOps.contain(image, (492, 324))
        canvas.paste(
            tile, (left + (492 - tile.width) // 2, 44 + (324 - tile.height) // 2)
        )
        area = image.crop((w // 2 - 82, h // 2 - 30, w // 2 + 82, h // 2 + 30))
        canvas.paste(area.resize((492, 180), Image.Resampling.NEAREST), (left, 388))
    pen.text(
        (16, 584),
        f"Image {int(groups[index])}    Native RGB above, same central detail at 3x below.",
        font=ImageFont.load_default(size=15),
        fill="#395979",
    )
    png = BytesIO()
    canvas.save(png, format="PNG")
    return png.getvalue()
