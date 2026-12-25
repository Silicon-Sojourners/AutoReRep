"""Label-blind, single-forward caches for original YOLO11n evaluation datasets."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import numpy as np
from PIL import Image

COCO_IDS = (
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    27,
    28,
    31,
    32,
    33,
    34,
    35,
    36,
    37,
    38,
    39,
    40,
    41,
    42,
    43,
    44,
    46,
    47,
    48,
    49,
    50,
    51,
    52,
    53,
    54,
    55,
    56,
    57,
    58,
    59,
    60,
    61,
    62,
    63,
    64,
    65,
    67,
    70,
    72,
    73,
    74,
    75,
    76,
    77,
    78,
    79,
    80,
    81,
    82,
    84,
    85,
    86,
    87,
    88,
    89,
    90,
)
VOC_NAMES = [
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
]
VOC_COCO = (4, 1, 14, 8, 39, 5, 2, 15, 56, 19, 60, 16, 17, 3, 0, 58, 18, 57, 6, 62)
COUNTS = {"coco": (128, 5000), "voc": (5011, 4952)}

# This is a data adapter, never a project worktree. The container has no labels,
# old predictions, agent files, network or model-service credentials.
_FORWARD = r"""
import sys
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
import torch
import ultralytics
from PIL import Image
from torchvision.ops import roi_align
from ultralytics import YOLO
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect.val import DetectionValidator

assert ultralytics.__version__ == '8.3.65'
torch.set_num_threads(1)
cv2.setNumThreads(1)

class Images(YOLODataset):
    def get_labels(self):
        rows=[]
        for path in self.im_files:
            with Image.open(path) as im:
                shape=(im.height,im.width)
            rows.append(dict(im_file=path,shape=shape,cls=np.empty((0,1),np.float32),
                        bboxes=np.empty((0,4),np.float32),normalized=True,bbox_format='xywh'))
        return rows

@torch.inference_mode()
def main():
    model=YOLO('/weights/yolo11n.pt').model.float().cuda().eval().fuse(verbose=False)
    spec=SimpleNamespace(conf=.001,iou=.7,single_cls=False,agnostic_nms=False,max_det=300)
    validator=SimpleNamespace(args=spec,lb=[])
    activation=[]
    model.model[0].register_forward_hook(lambda m,args,output: activation.append(output))
    print(torch.cuda.get_device_name(),flush=True)
    for split in sys.argv[1:]:
        dataset=Images(img_path='/'+split,imgsz=640,batch_size=16,augment=False,pad=.5,
                       rect=True,stride=32,data=dict(names=model.names))
        loader=torch.utils.data.DataLoader(dataset,batch_size=16,shuffle=False,
                       collate_fn=dataset.collate_fn,num_workers=2)
        groups=[]
        X=np.zeros((len(dataset),300,24),np.float32)
        for batch in loader:
            pixels=batch['img'].cuda().float()/255
            raw=model(pixels)
            feature=activation.pop()
            assert feature.shape[1]==16 and feature.shape[2]*2==pixels.shape[2]
            boxes=DetectionValidator.postprocess(validator,raw)
            pooled=roi_align(feature,[p[:,:4] for p in boxes],1,spatial_scale=.5,
                            sampling_ratio=2,aligned=True)
            chunks=pooled.flatten(1).split([len(p) for p in boxes])
            for i,(p,f) in enumerate(zip(boxes,chunks)):
                h,w=batch['ori_shape'][i]
                values=DetectionValidator._prepare_pred(validator,p,
                        dict(imgsz=pixels.shape[2:],ori_shape=(h,w),ratio_pad=batch['ratio_pad'][i]))
                row=X[len(groups)]
                row[:,6:8]=(w,h)
                row[:len(p),:6]=values.cpu().numpy()
                row[:len(p),8:]=f.cpu().numpy()
                groups.append(int(Path(batch['im_file'][i]).stem))
        assert len(groups)==len(dataset)
        np.savez('/out/'+split+'.npz',X=X,groups=np.array(groups,dtype=np.int64))
        print(split,len(groups),torch.cuda.max_memory_allocated()//2**20,'MiB',flush=True)
main()
"""

_FORMAT = """X and Q are float32 arrays [images,300,24] from one native YOLO11n forward per image. Each row is [x1,y1,x2,y2,score,class_id,width,height,16 features]. Image width and height in pixels are repeated across all rows. Score zero means padding. Features are 2x2 bilinear samples averaged by aligned ROIAlign on the layer-0 stride-2 activation, using the original detection region in network coordinates.
y has shape [images,max_objects,7] with [x1,y1,x2,y2,class_id,ignore,area]. A class_id of -1 means padding. Ground-truth ignore denotes COCO crowd or VOC difficult. Both box formats use native zero-based half-open pixel bounds. Class IDs are zero-based. Prediction format is [images,300,6] using the same first six columns and zero-score padding."""
_BASELINE = """\n\n\ndef baseline(X, y, Q):
    return Q[:, :, :6]
"""


def _root(home):
    return home / "opencases/studio27/vision"


def _images(root, slug, part):
    if slug == "coco":
        return root / ("coco128/images/train2017" if part == "fit" else "val2017")
    return (
        root
        / ("trainval" if part == "fit" else "test")
        / "VOCdevkit/VOC2007/JPEGImages"
    )


def _extract(root, slug, parts, work):
    command = [
        "docker",
        "run",
        "--rm",
        "--init",
        "--network",
        "none",
        "--gpus",
        "all",
        "--shm-size",
        "1g",
        "--entrypoint",
        "python",
        "-i",
        "-e",
        "PYTHONPATH=/deps",
        "-e",
        "YOLO_CONFIG_DIR=/tmp/settings",
        "-e",
        "OMP_NUM_THREADS=1",
        "-e",
        "OPENBLAS_NUM_THREADS=1",
    ]
    mounts = {
        "deps": root / "deps",
        "weights/yolo11n.pt": root / "yolo11n.pt",
        **{part: _images(root, slug, part) for part in parts},
    }
    for mount, path in mounts.items():
        if not path.exists():
            raise FileNotFoundError(path)
        command.extend(["-v", f"{path.resolve()}:/{mount}:ro"])
    command.extend(
        [
            "-v",
            f"{work.resolve()}:/out",
            "autorerep-project:local",
            "-B",
            "-u",
            "-",
            *parts,
        ]
    )
    subprocess.run(command, input=_FORWARD.encode(), check=True)


def _coco(home):
    path = home / "taskbench-sources/coco2017/instances_val2017.json"
    original = json.loads(path.read_text(encoding="utf8"))
    cats = {item["id"]: item["name"] for item in original["categories"]}
    names = [cats[i] for i in COCO_IDS]
    labels = {i["id"]: [] for i in original["images"]}
    for box in original["annotations"]:
        x, y, w, h = box["bbox"]
        labels[box["image_id"]].append(
            [
                x,
                y,
                x + w,
                y + h,
                COCO_IDS.index(box["category_id"]),
                box["iscrowd"],
                box["area"],
            ]
        )
    return names, labels


def _voc_xml(path):
    rows = []
    for item in ElementTree.parse(path).findall("object"):
        x, y, r, b = (
            float(item.findtext("bndbox/" + n))
            for n in ("xmin", "ymin", "xmax", "ymax")
        )
        x -= 1
        y -= 1
        rows.append(
            [
                x,
                y,
                r,
                b,
                VOC_NAMES.index(item.findtext("name")),
                int(item.findtext("difficult")),
                (r - x) * (b - y),
            ]
        )
    return rows


def _diagnostic(path, width, height):
    boxes = []
    if not path.exists():
        return boxes
    for raw in path.read_text().splitlines():
        if not raw.strip():
            continue
        c, x, y, w, h = map(float, raw.split())
        if not c.is_integer() or not 0 <= c < 80:
            raise ValueError("Invalid COCO label.")
        boxes.append(
            [
                (x - w / 2) * width,
                (y - h / 2) * height,
                (x + w / 2) * width,
                (y + h / 2) * height,
                c,
                0,
                w * h * width * height,
            ]
        )
    return boxes


def _pack(root, slug, part, x, groups, labels):
    folder = _images(root, slug, part)
    if slug == "voc":
        split = "trainval" if part == "fit" else "test"
        listed = (
            (folder.parent / "ImageSets/Main" / (split + ".txt")).read_text().split()
        )
        ids = {int(i) for i in listed}
        names = {int(k): k for k in listed}
        remap = np.full(80, -1)
        remap[list(VOC_COCO)] = np.arange(20)
    else:
        ids = (
            set(labels)
            if part == "target"
            else {int(i.stem) for i in folder.glob("*.jpg")}
        )
    if set(groups) != ids or len(groups) != len(ids) or x.shape != (len(ids), 300, 24):
        raise ValueError("The original split and detector rows do not agree.")
    rows = []
    for image, key in zip(x, groups, strict=True):
        if slug == "voc":
            rows.append(_voc_xml(folder.parent / "Annotations" / (names[key] + ".xml")))
            classes = remap[image[:, 5].astype(int)]
            keep = (classes >= 0) & (image[:, 4] > 0)
            kept = image[keep]
            kept[:, 5] = classes[keep]
            image[:, :6] = 0
            image[:, 8:] = 0
            image[: len(kept)] = kept
        elif part == "fit":
            path = root / "coco128/labels/train2017" / f"{key:012d}.txt"
            rows.append(_diagnostic(path, *image[0, 6:8].astype(float)))
        else:
            rows.append(labels[key])
    y = np.zeros((len(rows), max(1, max(map(len, rows))), 7), float)
    y[:, :, 4] = -1
    for i, boxes in enumerate(rows):
        if boxes:
            y[i, : len(boxes)] = boxes
    return y


def prepare(slug: str, home: Path, dest: Path):
    """Register complete source panels. Do not score or expose target rows."""
    home, dest = Path(home), Path(dest)
    root = _root(home)
    fit, target = COUNTS[slug]
    names, labels = _coco(home) if slug == "coco" else (VOC_NAMES, {})
    source = dest / "source"
    source.mkdir(parents=True, exist_ok=True)
    parts = [part for part in ("fit", "target") if not (dest / f"{part}.npz").exists()]
    if parts:
        with TemporaryDirectory(dir=dest) as tmp:
            work = Path(tmp)
            _extract(root, slug, parts, work)
            for part in parts:
                with np.load(work / f"{part}.npz", allow_pickle=False) as z:
                    x, groups = z["X"], z["groups"]
                y = _pack(root, slug, part, x, groups, labels)
                if (
                    len(groups) != (fit if part == "fit" else target)
                    or not np.isfinite(x).all()
                ):
                    raise ValueError("Incomplete or invalid frozen model output.")
                np.savez(work / "pack.npz", X=x, y=y, groups=groups)
                (work / "pack.npz").replace(dest / f"{part}.npz")
    with (
        np.load(dest / "fit.npz", allow_pickle=False) as a,
        np.load(dest / "target.npz", allow_pickle=False) as b,
    ):
        if (
            len(a["groups"]) != fit
            or len(b["groups"]) != target
            or np.intersect1d(a["groups"], b["groups"]).size
        ):
            raise ValueError("Incorrect or overlapping original detection splits.")
    coco = slug == "coco"
    split_note = (
        "COCO128 consists of 128 train2017 diagnostic images with original YOLO labels, not the full COCO training split. The complete COCO val2017 panel contains 5,000 images. COCOeval bbox AP averages IoU 0.50 to 0.95, 101 recall levels, 100 detections per image per category and the nonempty categories. COCO export rounds xywh to 3 and scores to 5 decimal places."
        if coco
        else "The complete PASCAL VOC 2007 trainval and test panels contain 5,011 and 4,952 images. COCO predictions are mapped to the 20 shared VOC categories after NMS. VOC 2007 AP averages 11 interpolated precision values per class at IoU >0.5 and ignores difficult objects."
    )
    note = " ".join(
        [
            _FORMAT,
            "Frozen YOLO11n COCO weights. Ultralytics 8.3.65 rectangular validation batches of 16 at 640, FP32, score floor 0.001, multi-label class-wise NMS at 0.7 and max 300. Scores are reported as percentages.",
            split_note,
            "Classes in index order: " + ", ".join(names) + ".",
        ]
    )
    (source / "pretrained.py").write_text(
        '"""' + note + '"""' + _BASELINE, encoding="utf8"
    )
    info = {
        "title": "YOLO11n · " + ("COCO 2017" if coco else "PASCAL VOC 2007"),
        "model": "YOLO11n",
        "dataset": "COCO 2017 val" if coco else "PASCAL VOC 2007 test",
        "metric": "coco_ap" if coco else "voc_ap",
        "higher": True,
        "unit": "%",
        "goal": "Improve COCO bounding-box average precision."
        if coco
        else "Improve PASCAL VOC 2007 detection mean average precision.",
        "data_note": note,
        "fit_count": fit,
        "target_count": target,
    }
    (dest / "descriptor.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf8"
    )
    return info


def sample(slug, home, X, y, baseline, candidate, groups, index):
    """Render the same source image in all three panels. No cached result pictures."""
    from io import BytesIO

    from PIL import ImageDraw, ImageFont, ImageOps

    root = _root(Path(home))
    key = int(groups[index])
    name = f"{key:012d}.jpg" if slug == "coco" else f"{key:06d}.jpg"
    (path,) = [
        p
        for part in ("fit", "target")
        if (p := _images(root, slug, part) / name).is_file()
    ]
    with Image.open(path) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
    if image.size != tuple(X[index, 0, 6:8]):
        raise ValueError("Photo and detector coordinate spaces do not match.")
    names = _coco(Path(home))[0] if slug == "coco" else VOC_NAMES
    tile = ImageOps.contain(image, (512, 460))
    sx, sy = tile.width / image.width, tile.height / image.height
    canvas = Image.new("RGB", (3 * 528 + 16, tile.height + 90), "#f4f7fc")
    pen = ImageDraw.Draw(canvas)
    headers = ("Original model", "Intervention", "Ground truth")
    colors = ("#3864bc", "#007c86", "#224966")
    for i, rows in enumerate((baseline[index], candidate[index], y[index])):
        color = colors[i]
        pos = 16 + i * 528
        pen.text(
            (pos, 10), headers[i], font=ImageFont.load_default(size=19), fill=color
        )
        view = tile.copy()
        draw = ImageDraw.Draw(view)
        labels = []
        for row in rows:
            if row[4] < (0 if i == 2 else 0.25):
                continue
            label = names[int(row[4] if i == 2 else row[5])]
            label += (" (ignore)" if row[5] else "") if i == 2 else f" {row[4]:.4f}"
            box = np.rint(row[:4] * [sx, sy, sx, sy]).astype(int).tolist()
            draw.rectangle(box, outline="#f9fbff", width=3)
            draw.rectangle(box, outline=color, width=2)
            labels.append((box, label))
        occupied = []
        font = ImageFont.load_default(size=14)
        for (l, t, r, b), label in labels:
            w = round(draw.textlength(label, font=font)) + 8
            choices = [
                (max(0, min(u, view.width - w)), max(0, min(v, view.height - 21)))
                for v in (t - 21, t, b - 21, b, t - 42, b + 21)
                for u in (l, r - w)
            ]
            left, top = next(
                (
                    (u, v)
                    for u, v in choices
                    if all(
                        u + w < x0 or u > x1 or v + 21 < y0 or v > y1
                        for x0, y0, x1, y1 in occupied
                    )
                ),
                choices[0],
            )
            occupied.append((left, top, left + w, top + 21))
            draw.rounded_rectangle(occupied[-1], 3, color)
            draw.text((left + 4, top + 2), label, font=font, fill="white")
        canvas.paste(view, (pos + (512 - view.width) // 2, 42))
    pen.text(
        (16, canvas.height - 34),
        f"{name}    Prediction overlay: scores >= 0.25. All submitted detections are scored.",
        fill="#395979",
        font=ImageFont.load_default(size=15),
    )
    stream = BytesIO()
    canvas.save(stream, format="PNG")
    return stream.getvalue()
