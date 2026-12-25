"""Ask the investigator for a falsifiable manipulation, then test it before algorithm design."""

import json
from pathlib import Path

from pydantic import BaseModel, Field

from ..local import save_json, timestamp
from . import sandbox
from .scientist import log


class Probe(BaseModel):
    claim: str
    alternative: str
    prediction: str
    sites: list[str] = Field(min_length=1, max_length=4)
    code: str


def investigate(job, r):
    lab = r["lab"]
    name = "E" + str(r["round"])
    probes = lab.setdefault("localization", {})
    if name in probes:
        return probes[name]
    driver = (job.root / "driver.py").read_text("utf8")
    if "localize" not in driver:
        return None
    prompt = """You are AutoReRep's mechanism investigator. Use the task, actual internal measurements and stated data semantics to infer a candidate mechanism and a plausible rival. Choose a controlled input change and an activation-transfer test that would separate their predictions. Explain both predictions in English and justify why the controlled change should preserve ground truth. Report uncertainty if that assumption is fragile.
Implement def contrast(x): as a deterministic per-example tensor map with the original shape. Optionally define def project(name,h,other): returning the same-shaped increment to transfer from other into h. The default is other-h. Use only torch, math and F. No targets, random draws, cross-example statistics, external files or network. Select real invoked module names in sites, using dotted names for nested modules. The platform compares forward and reverse repair, disruption and norm-matched random controls at individual and joint sites on the same fit prefix. These measurements can localize a possible mechanism but cannot validate a generalization claim."""
    context = dict(
        task=r["task"],
        goal=r["question"],
        shape=r["card"]["shape"],
        observations=lab["observations"],
        architecture=driver.split("def inspect_forward")[0],
        previous=r["research"]["history"],
        question=lab.get("next_question"),
    )
    for i in range(2):
        plan = job.ask(r, "localize", prompt, context, Probe)
        study = dict(
            **plan.model_dump(),
            planned_at=timestamp(),
            scope="fit",
            status="registered",
        )
        file = job.root / (name + ".localization-" + str(i + 1) + ".json")
        save_json(file, study)
        try:
            plugin = plan.code.strip().removeprefix("```python").removesuffix("```")
            payload = job.dispatch(
                r, "fit", plugin, ("localize",), probe_sites=plan.sites
            )
            result = json.loads(payload["localize_trace"].tobytes())
            study.update(result=result, status="measured", time=timestamp())
        except (sandbox.SandboxError, ValueError, KeyError) as e:
            study.update(error=str(e)[:340], status="unresolved")
            context["repair"] = study.copy()
        save_json(file, study)
        if study["status"] == "measured":
            break
    probes[name] = study
    log(
        r,
        "patch",
        study["claim"]
        + " · "
        + ("已完成双向测量，限拟合数据。" if "result" in study else "本次定位未决。"),
    )
    job.ws.save(r)
    return study


def _prefix_metrics(task, p, y, unavailable):
    """This function is copied into the isolated torch guest, never called by the host."""
    import torch

    p = p.double()
    y = y.double()

    def absent(reason, *metrics):
        unavailable.update(dict.fromkeys(metrics, reason))
        return {}

    if task in ("classification", "graph", "pointcloud", "readout"):
        # Use decoded probabilities, including the scored log-loss floor.
        p = p / p.sum(1, keepdim=True)
        labels = y.long()
        correct = (p.argmax(1) == labels).double()
        classes = labels.unique()
        assigned = p.gather(1, labels[:, None]).flatten()
        error = p - torch.nn.functional.one_hot(labels, p.shape[1])
        return {
            "accuracy": correct.mean(),
            "balanced_accuracy": torch.stack(
                [correct[labels == k].mean() for k in classes]
            ).mean(),
            "classes_present": len(classes),
            "log_loss": -assigned.clamp_min(1e-15).log().mean(),
            "brier": error.square().sum(1).mean(),
        }
    if task == "forecasting":
        error = (p - y).abs()
        k = (y.shape[1] + 9) // 10
        peaks = y.argsort(dim=1, descending=True, stable=True)[:, :k]
        return {
            "mae": error.mean(),
            "rmse": error.square().mean().sqrt(),
            "peak_mae": error.gather(1, peaks).mean(),
        }
    if task == "retrieval":
        # Training pairs are aligned. For each direction use the last rank
        # occupied by a tie. Never assume an arbitrary shuffled gallery is aligned.
        keys = torch.arange(len(y), device=y.device)
        if p.shape != (len(y), len(y)) or not torch.equal(y, keys):
            return absent(
                "拟合图文映射不可识别",
                "image_to_text_r1",
                "text_to_image_r1",
                "recall1",
                "recall5",
            )
        correct = p.diag()
        forward = (p >= correct[:, None]).sum(1)
        reverse = (p >= correct[None, :]).sum(0)
        all_ranks = torch.cat((forward, reverse))
        return {
            "image_to_text_r1": (forward == 1).double().mean(),
            "text_to_image_r1": (reverse == 1).double().mean(),
            "recall1": (all_ranks == 1).double().mean(),
            "recall5": (all_ranks <= 5).double().mean(),
        }
    if task == "segmentation":
        fg = p >= 0.5
        labels = y.bool()
        values = {"pixel_accuracy": (fg == labels).double().mean()}
        if labels.all() or not labels.any():
            absent("拟合前缀未覆盖前景和背景", "foreground_iou", "miou")
        else:
            positive = (fg & labels).double().sum() / (fg | labels).sum()
            negative = (~fg & ~labels).double().sum() / (~fg | ~labels).sum()
            values.update(foreground_iou=positive, miou=(positive + negative) / 2)
        return values
    if task == "restoration":
        error = p - y
        mse = error.flatten(1).square().mean(1)
        values = {
            "mae": error.abs().mean(),
            "psnr": -10 * mse.clamp_min(1e-12).log10().mean(),
        }
        if min(p.shape[-2:]) < 11:
            absent("图像尺寸不够 11 × 11", "ssim")
            return values
        # Valid convolution on each color plane, population moments only.
        window = torch.arange(-5, 6, device=p.device, dtype=p.dtype)
        window = torch.softmax(-0.5 * (window / 1.5).square(), 0)
        planes = torch.cat((p, y, p * p, y * y, p * y)).reshape(-1, 1, *p.shape[-2:])
        rows = torch.nn.functional.conv2d(planes, window.view(1, 1, 1, 11))
        a, b, aa, bb, ab = torch.nn.functional.conv2d(
            rows, window.view(1, 1, 11, 1)
        ).chunk(5)
        spread = (aa - a * a).clamp_min(0) + (bb - b * b).clamp_min(0)
        values["ssim"] = (
            ((2 * a * b + 0.0001) * (2 * (ab - a * b) + 0.0009))
            / ((a * a + b * b + 0.0001) * (spread + 0.0009))
        ).mean()
        return values
    if task == "detection":
        names = ("ap", "ap50", "ap75", "ar100")
        # This base checkpoint predicts one box per image. There is no
        # competing prediction for a matched annotation at any IoU threshold.
        if p.shape[1:] != (1, 5):
            return absent("多框匹配需由完整定位评测器计算", *names)
        count = y[:, :, 4].sum()
        if not count:
            return absent("拟合前缀没有可评价的标注框", *names)
        lo = torch.maximum(p[:, :, :2], y[:, :, :2])
        hi = torch.minimum(p[:, :, 2:4], y[:, :, 2:4])
        overlap = (hi - lo).clamp_min(0).prod(2)
        area = (p[:, :, 2:4] - p[:, :, :2]).prod(2) + (y[:, :, 2:4] - y[:, :, :2]).prod(
            2
        )
        overlap = torch.where(
            y[:, :, 4] > 0, overlap / (area - overlap).clamp_min(1e-30), 0
        )
        conf = p[:, 0, 4]
        valid = conf > 0
        if not valid.any():
            return dict.fromkeys(names, 0.0)
        order = conf[valid].argsort(descending=True, stable=True)
        best = overlap.amax(1)[valid][order]
        cutoffs = torch.arange(50, 100, 5, device=p.device, dtype=p.dtype) / 100
        hits = (best[:, None] >= cutoffs).cumsum(0).double()
        precision = hits / torch.arange(1, len(order) + 1, device=p.device)[:, None]
        levels = torch.arange(101, device=p.device)
        reachable = hits[:, :, None] * 100 >= count * levels
        ap = (precision[:, :, None] * reachable).amax(0).mean(1)
        return {
            "ap": ap.mean(),
            "ap50": ap[0],
            "ap75": ap[5],
            "ar100": (hits[-1] / count).mean(),
        }
    return absent("未知任务，未推断任务原生指标", "task_metrics")


def patch_driver(code, sites):
    from inspect import getsource

    module = Path(__file__).with_name("counterfactual.py").read_text("utf8")
    return (
        module
        + "\n"
        + getsource(_prefix_metrics)
        + f"""
test_env=dict(torch=torch,math=math,F=F)
exec(compile({code!r}, 'perturb.py', 'exec'),test_env)
def localize(net,x,y,text,seed):
    import json
    unavailable = dict()
    def measure(z):
        values=_prefix_metrics(net.task,decode(net.task,z),y,unavailable)
        return dict(loss=objective(net.task,z,y).item(),**values)
    scores=patch_effects(net,x,test_env['contrast'],{sites!r},lambda m,q:m(q,text),measure,seed,test_env.get('project'))
    scores.update(scope='fit_train_prefix',formal=False,unavailable=unavailable,
        metric_note='Fit-prefix observations only. benefit and advantage are loss-based. Other quantities use native task units. Balanced accuracy covers present classes only. These observations cannot establish generalization or mechanism.')
    return dict(trace=np.frombuffer(json.dumps(scores,allow_nan=False).encode('utf8'),dtype=np.uint8))
"""
    )
