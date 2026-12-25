"""Native-coordinate detection loader and standardized AP fixtures."""

import json
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from autorerep.openlab import detection_data as data
from autorerep.openlab.detection_metric import compare


def arrays():
    x = np.zeros((3, 4, 24), np.float32)
    x[:, :, 6:8] = [120, 80]
    y = np.zeros((3, 2, 7), float)
    y[:, :, 4] = -1
    y[:, 0] = [0, 0, 10, 10, 0, 0, 100]
    y[:, 1] = [15, 15, 35, 35, 1, 0, 400]
    p = x[:, :, :6].copy()
    p[:, 0] = [0, 0, 10, 10, 0.9, 0]
    p[:, 1] = [15, 15, 35, 35, 0.8, 1]
    return x, y, p, np.array([21, 8, 31])


@pytest.mark.parametrize("metric", ["coco_ap", "voc_ap"])
def test_complete_detector_and_category_wins(metric):
    if metric == "coco_ap":
        pytest.importorskip("pycocotools")
    x, y, p, ids = arrays()
    q = p.copy()
    q[:, 1, 5] = 2
    result = compare(metric, x, y, q, p, ids, final=True)
    assert result["baseline"] == pytest.approx(50)
    assert result["candidate"] == pytest.approx(100)
    assert result["wins"] == 1 and result["losses"] == 0
    assert result["interval"] == pytest.approx([50, 50])
    assert result["details"]["win_unit"] == "classes"


def test_coco_category_crowd_and_distinct_iou_thresholds():
    pytest.importorskip("pycocotools")
    x, y, p, ids = arrays()
    # The small prediction is completely contained in crowd. COCO ignores it
    # using intersection over the detection area, with no false positive cost.
    y[:, 1] = [20, 20, 60, 60, 0, 1, 1600]
    p[:, 1] = [30, 30, 33, 33, 0.99, 0]
    candidate = p.copy()
    candidate[:, 0, 2] = 6.1
    result = compare("coco_ap", x, y, p, candidate, ids, final=False)
    assert result["baseline"] == pytest.approx(100)
    assert result["candidate"] == pytest.approx(30)
    assert result["details"]["candidate"]["ap50"] == pytest.approx(100)
    assert result["details"]["candidate"]["ap75"] == 0
    assert result["interval"] is None


def test_voc_difficult_and_strict_half_overlap():
    x, y, p, ids = arrays()
    y[:, 1, 4:6] = [0, 1]
    p[:, 1, 4:6] = [0.99, 0]
    q = p.copy()
    q[:, 0, 2] = 5
    result = compare("voc_ap", x, y, p, q, ids, final=False)
    assert result["baseline"] == 100 and result["candidate"] == 0


def test_voc_eleven_point_interpolation_and_duplicate_predictions():
    x, y, p, ids = arrays()
    y[:, 1, 4] = -1
    p[:, 1] = 0
    p[0, 0, 4] = 0.95
    p[0, 1] = [0, 0, 10, 10, 0.94, 0]
    p[2] = 0
    result = compare("voc_ap", x, y, p, p * 0, ids, final=False)
    assert result["baseline"] == pytest.approx(100 * (4 + 3 * 2 / 3) / 11)
    assert result["candidate"] == 0


@pytest.mark.parametrize(
    "col,value", [(0, -0.1), (2, 200), (4, 1.01), (4, np.nan), (5, 0.1), (5, 20)]
)
def test_reject_malformed_boxes(col, value):
    x, y, p, ids = arrays()
    q = p.copy()
    q[0, 0, col] = value
    with pytest.raises(ValueError):
        compare("voc_ap", x, y, p, q, ids, final=False)


def test_packed_voc_preserves_source_ids_native_bounds_and_layers(
    tmp_path, monkeypatch
):
    home = tmp_path
    root = data._root(home)
    monkeypatch.setitem(data.COUNTS, "voc", (1, 1))
    for role, key in [("fit", 9), ("target", 17)]:
        folder = data._images(root, "voc", role)
        folder.mkdir(parents=True)
        Image.new("RGB", (120, 80), "gray").save(folder / f"{key:06d}.jpg")
        partition = "trainval" if role == "fit" else "test"
        labels = folder.parent / "Annotations"
        labels.mkdir()
        (labels / f"{key:06d}.xml").write_text(
            "<annotation><object><name>dog</name><difficult>0</difficult><bndbox><xmin>2</xmin><xmax>11</xmax><ymin>3</ymin><ymax>12</ymax></bndbox></object></annotation>"
        )
        indices = folder.parent / "ImageSets/Main"
        indices.mkdir(parents=True)
        (indices / f"{partition}.txt").write_text(f"{key:06d}\n")

    def extract(root, slug, parts, work):
        for part in parts:
            x = np.zeros((1, 300, 24), np.float32)
            x[:, :, 6:8] = [120, 80]
            x[0, 0, :6] = [0, 0, 20, 20, 0.9, 79]
            x[0, 1, :6] = [1, 2, 11, 12, 0.85, 16]
            x[0, 1, 8:] = 42
            np.savez(work / f"{part}.npz", X=x, groups=[9 if part == "fit" else 17])

    monkeypatch.setattr(data, "_extract", extract)
    dest = home / "project"
    info = data.prepare("voc", home, dest)
    assert json.loads((dest / "descriptor.json").read_text(encoding="utf-8")) == info
    assert sorted(p.name for p in (dest / "source").iterdir()) == ["pretrained.py"]
    with np.load(dest / "fit.npz") as rows:
        x, y, groups = rows["X"], rows["y"], rows["groups"]
        assert set(rows.files) == {"X", "y", "groups"}
        assert x[0, 0, 5] == 11 and np.all(x[0, 0, 8:] == 42)
        assert np.count_nonzero(x[0, :, 4]) == 1
        assert y[0, 0].tolist() == [1, 2, 11, 12, 11, 0, 100]
        png = data.sample("voc", home, x, y, x[:, :, :6], x[:, :, :6], groups, 0)
        Image.open(BytesIO(png)).verify()
