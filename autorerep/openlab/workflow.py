"""The open experiment branch of the local research graph."""

from copy import deepcopy
from threading import Event
from time import monotonic

import numpy as np
from langgraph.graph import END, START, StateGraph

from ..advisor import ModelUnavailable
from ..graph import State, qualified
from ..local import read_json, save_json, timestamp
from ..planning import new_run
from . import measure, sandbox, project, continuity
from .scientist import Scientist, _links, log

TITLES = dict(
    ground="核对材料",
    search="检索与设计",
    code="编写实验程序",
    review="核对实验实现",
    pilot="先导检验",
    freeze="登记正式协议",
    execute="隔离执行",
    audit="独立复算",
    reflect="解释与修订",
    decide="证据决策",
    finish="归纳研究结果",
)
MAX_VERSIONS = 3


def begin(ws, kb, spec, *, runtime=None, structured=False):
    if (
        spec.dataset not in measure.DATASETS
        or spec.initialization
        or spec.fraction is not None
        or spec.strategy != "auto"
    ):
        raise ValueError(
            "代码实验需使用支持的数据，不沿用压缩模式的模型与固定投影条件。"
        )
    if spec.mode == "offline" or not ws.key:
        raise ValueError("代码实验需要在线研究员，请在本地设置中配置模型。")
    if spec.dataset == "npz" and not structured:
        if not spec.upload or not (ws.uploads / (spec.upload + ".npz")).is_file():
            raise ValueError("请先导入数值 NPZ。")
    else:
        spec.upload = None
    if spec.unit_id:
        u = kb.detail(spec.unit_id)
        if not u or u["kind"] != "unit" or not _links(u):
            raise ValueError(
                "指定单元缺少可追溯的正向方法关系，不能把对照关系当成方法出处。"
            )
    runtime = runtime or sandbox.status()
    if not runtime["available"]:
        raise ValueError(runtime["detail"])
    if "rounds" not in spec.model_fields_set:
        spec.rounds = 3
    spec.mode = "model"
    if spec.dataset == "digits_geometry":
        spec.goal = "diagnosis"
    r = new_run(spec, ws.config["model"])
    r["engine_version"] = "1.0"
    r["research"] = continuity.empty()
    r["evidence"] = []
    r["lab"] = dict(
        trials=[],
        target=None,
        selected=None,
        tools=[],
        analysis="",
        limits="",
        runtime=runtime["detail"],
        image=runtime.get("image"),
        next_question="",
    )
    return r


def step(r, following, summary):
    r.update(next=following, summary=summary)
    r["events"].append(
        dict(
            time=timestamp(),
            round=r["round"],
            stage=r["stage"],
            title=TITLES[r["stage"]],
            summary=summary,
            details={},
        )
    )


def current(r):
    return r["lab"]["target"] or r["lab"]["trials"][-1]


def attach(t, filename):
    if filename not in t["files"]:
        t["files"].append(filename)
    return filename


def outcome(r, t, result):
    t["audit"] = result
    t["state"] = {"X": "无效", "U": "未决"}.get(
        result["validity"], "支持" if result["direction"] == 1 else "限制"
    )
    result["id"] = t["id"]
    r.setdefault("evidence", []).append(
        {k: result[k] for k in ("id", "validity", "direction", "level", "summary")}
    )
    budget = r["budget"]
    budget["completed"] = sum(bool(t["audit"]) for t in r["lab"]["trials"])
    budget["eligible"] = sum(
        qualified(t["audit"]) for t in r["lab"]["trials"] if t["audit"]
    )
    if t["id"] == "T1":
        action = r["directions"][0]
        if (
            result["level"] == "A"
            and result["validity"] == "V"
            and result["direction"] == 1
        ):
            action["status"] = "validated"
            r["validated"] = ["D1"]
        else:
            action["status"] = "rejected" if result["direction"] == -1 else "pending"
    log(r, "audit", t["id"] + " · " + result["summary"])
    step(r, "reflect", result["summary"])


def fail(r, reason, validity="X"):
    t = current(r)
    outcome(
        r,
        t,
        dict(
            validity=validity,
            level=None,
            direction=None,
            summary=reason,
            eligible=False,
            metric=t["plan"]["metric"],
            n=0,
            scores={},
            comparisons=[],
            checks=[dict(name=TITLES[r["stage"]], passed=False, detail=reason)],
        ),
    )


def probe(raw, plan):
    if (
        "probe" not in raw
        or not np.isfinite(raw["probe"]).all()
        or np.asarray(raw["probe"]).size != 1
        or np.asarray(raw["probe"]).dtype.kind not in "fiu"
    ):
        raise ValueError("缺少按计划计算的单个数值 probe。")
    value = float(np.asarray(raw["probe"]).item())
    threshold = plan["threshold"]
    passed = value <= threshold if plan["operator"] == "<=" else value >= threshold
    return value, passed


def opening(plan, raw):
    if "width" in plan and any(
        k not in raw or raw[k].ndim != 2 or raw[k].shape[1] != plan["width"]
        for k in measure.ARMS
    ):
        raise ValueError("三组都要符合计划登记的维度 " + str(plan["width"]))
    if {"file", "allow_pickle"}.intersection(raw):
        raise ValueError("file 和 allow_pickle 为保留字段。")
    extra = [
        k
        for k, v in raw.items()
        if k not in measure.ARMS and (v.size != 1 or k == "reference")
    ]
    if extra:
        raise ValueError(
            "请去掉这些额外返回项 "
            + ", ".join(extra)[:140]
            + "。只返回 candidate、baseline、control、probe 四项。独立参照由宿主提供。"
        )
    measurements = {k: float(v.item()) for k, v in raw.items() if k not in measure.ARMS}
    if len(measurements) > 9 or len(measurements) + 3 != len(raw):
        raise ValueError("仅返回三组预测、probe 和至多八个数值标量。")
    value, passed = probe(raw, plan)
    return (
        measurements,
        passed,
        f"实测 {value!r}，要求 {plan['operator']} {plan['threshold']!r}。",
    )


def frozen(root, t, dataset, seed, role, indices, family_size):
    """The execution contract includes the code itself, not a mutable file reference."""
    name = t["id"] + ".protocol.json"
    p = dict(
        id=t["id"],
        type="Intervention" if role == "target" else "Hypothesis",
        role=role,
        dataset=dataset,
        seed=seed,
        source=t.get("from"),
        code=t["attempts"][-1]["code"],
        version=t["attempts"][-1]["version"],
        plan=t["plan"],
        registered=timestamp(),
        labels="audit only",
        estimator="mean paired loss difference, control minus candidate",
        interval="95% simultaneous Bonferroni percentile bootstrap",
        replicates=measure.replicates(family_size),
        criterion="all three lower bounds > margin",
        indices=indices,
        family_size=family_size,
        selection="largest lower confidence bound vs independent reference among eligible trials",
        probe=t["diagnostics"]["probe"],
        matched_arms=list(measure.ARMS),
    )
    if (root / name).exists():
        previous = read_json(root / name)
        if previous != {**p, "registered": previous["registered"]}:
            raise ValueError("与已登记实验内容不一致。")
    else:
        save_json(root / name, p)
    attach(t, name)


def equivalence(left, right, task):
    """Compare independently generated implementations on the same unlabeled pilot rows."""
    errors = {}
    for name in (*measure.ARMS, "probe"):
        a = np.asarray(left[name], dtype=float)
        b = np.asarray(right[name], dtype=float)
        if name == "probe":
            a, b = a.ravel(), b.ravel()
        if a.shape != b.shape:
            raise ValueError(f"独立实现的 {name} 形状不同。请核对设计中的维数。")
        if task == "geometry" and name != "probe":
            # Pairwise distances remove arbitrary translations and sign/rotation of a basis.
            from scipy.spatial.distance import pdist

            a, b = pdist(a), pdist(b)
        if not np.allclose(a, b, rtol=1e-5, atol=1e-7):
            raise ValueError(
                f"{name} 与独立按公式编写的先导实现不符。核对归一化、均值分母、索引、初始化和随机种子。"
            )
        errors[name] = float(np.max(np.abs(a - b), initial=0))
    return errors


class OpenResearch:
    def __init__(self, workspace, kb, run, pause=None, client=None):
        self.ws, self.kb, self.root = workspace, kb, workspace.folder(run["id"])
        self.pause = pause or Event()
        self.agent = Scientist(workspace.key_for(run["model"]), run["model"], kb, client)
        self.active = 0.0

    def save(self, t, name, obj):
        save_json(self.root / attach(t, t["id"] + "." + name + ".json"), obj)

    def parts(self, role):
        with np.load(self.root / "private" / (role + ".npz"), allow_pickle=False) as f:
            return dict(f)

    def inputs(self, r, x):
        fit = self.parts("fit")
        data = {"X_train": fit["X"], "X_eval": x}
        if r["card"]["task"] != "geometry":
            data["y_train"] = fit["y"]
        if r.get("use_model") and r["card"]["task"] != "geometry":
            with np.load(
                self.root / "private/checkpoint.npz", allow_pickle=False
            ) as weights:
                data.update(dict(weights))
        return data

    def available(self, r):
        return (
            sandbox.status(project.runtime_options(r["resources"]))
            if r.get("resources")
            else sandbox.status()
        )

    def compute(self, r, source, x, seed, *, formal=None):
        if not r.get("resources"):
            return sandbox.execute(source, self.inputs(r, x), seed)
        if read_json(self.root / "brief.json")["resources"] != r["resources"]:
            raise ValueError("资源与立项时的配置不一致。")
        opts = project.runtime_options(r["resources"])
        if r.get("torch_project"):
            from . import takeover

            if (
                read_json(self.root / "takeover.json") != r["lab"]["takeover"]
                or seed != r["seed"]
            ):
                raise ValueError("工程接管记录与本轮协议不一致。")
            raw = takeover.execute(
                self.root, r, source, self.inputs(r, x), save_state=formal is not None
            )
        else:
            raw = sandbox.execute(source, self.inputs(r, x), seed, resources=opts)
        if opts["torch"]:
            from .training import receive

            if (
                not formal
                and set(raw) - {"gpu_peak_mb"} == {"probe"}
                and not probe(raw, current(r)["plan"])[1]
            ):
                return raw
            receive(self.root, r, raw, formal)
        return raw

    def ground(self, r):
        upload = self.ws.uploads / (r["upload"] + ".npz") if r.get("upload") else None
        observe = r.get("brief", {}).get("kind") == "analyze"
        checkpoint = (
            self.root / "private/checkpoint.npz"
            if observe and r.get("use_model")
            else None
        )
        card, parts = measure.prepare(
            r["dataset"], r["seed"], upload, observe=observe, checkpoint=checkpoint
        )
        if "brief" in r:
            card.update(
                brief=r["brief"],
                materials=r["materials"],
                model_shape=r["model_shape"],
                initial_state="checkpoint"
                if r.get("use_model")
                else "declared"
                if r.get("use_code")
                else "default",
                representation="first_layer" if checkpoint else "input",
                trainable=r["resources"]["torch"],
                device="cuda" if r["resources"]["gpu"] else "cpu",
                epochs=r["resources"]["epochs"],
            )
            if r.get("torch_project"):
                card["initial_state"] = "project"
            if observe:
                card["description"] = (
                    "只读已导入检查点的首层表征"
                    if checkpoint
                    else "只读输入表征；不使用标签，不训练。"
                )
        private = self.root / "private"
        private.mkdir(exist_ok=True)
        # Keep future panels blind. Split each class separately when classes are sparse.
        diag = parts.pop("diagnosis")
        n = len(diag["X"])
        clusters = [np.arange(n)]
        if card["task"] == "classification":
            clusters = [
                np.flatnonzero(diag["y"] == k) for k in range(card["n_classes"])
            ]
        count = max(
            1,
            min(
                r["rounds"],
                n // (30 if card["task"] == "geometry" else 12),
                min(map(len, clusters)),
            ),
        )
        card["panels"] = count
        bins = [np.array_split(group, count) for group in clusters]
        for i in range(count):
            ids = np.sort(np.concatenate([group[i] for group in bins]))
            parts[f"diagnosis-{i + 1}"] = {key: arr[ids] for key, arr in diag.items()}
        card["panel_sizes"] = [
            len(parts[f"diagnosis-{i + 1}"]["X"]) for i in range(count)
        ]
        for role, part in parts.items():
            np.savez(private / (role + ".npz"), **part)
        if card["task"] == "geometry":
            r["goal"] = "diagnosis"
        r["card"] = dict(**card, knowledge=self.kb.stats(), goal=r["goal"], version=2)
        save_json(self.root / "task-v1.json", r["card"])
        save_json(
            self.root / "roles.json", {k: v["index"].tolist() for k, v in parts.items()}
        )
        r["round"] = 1
        step(r, "search", f"已划分 {card['n_samples']} 个样本，评估标签仅供独立复算。")

    def timeout(self, r):
        return bool(
            r["max_minutes"]
            and r["budget"]["active_seconds"] + monotonic() - self.active
            >= 60 * r["max_minutes"]
        )

    def search(self, r):
        if self.timeout(r):
            return step(r, "decide", "探索预算已耗尽。")
        lab = r["lab"]
        if r.get("torch_project"):
            from . import takeover

            if "takeover" not in lab:
                if read_json(self.root / "brief.json")["resources"] != r["resources"]:
                    raise ValueError("计算资源与立项记录不符。")
                takeover.bind(self, r)
        elif r["card"].get("trainable") and "initial_scale" not in lab:
            from .training import assemble

            if read_json(self.root / "brief.json")["resources"] != r["resources"]:
                raise ValueError("计算资源与立项记录不符。")
            # Same driver, same seed, fit only. No optimizer, evaluation rows or targets.
            code = assemble(r["card"])
            inputs = self.inputs(r, np.empty((0, r["card"]["n_features"])))
            try:
                stats = sandbox.execute(
                    code,
                    inputs,
                    r["seed"],
                    resources=project.runtime_options(r["resources"]),
                )
            except sandbox.SandboxError as exc:
                raise ModelUnavailable(
                    "初始化失败，请检查运行环境或资源。" + str(exc)[:140]
                ) from None
            lab["initial_scale"] = {
                k: float(x.item()) for k, x in stats.items() if k != "gpu_peak_mb"
            }
            save_json(self.root / "initial-scale.json", lab["initial_scale"])
            log(r, "initial_scale", "拟合区前向观察完成，未更新权重。")
            self.ws.save(r)
        if r.get("use_native") and "loss" in lab["takeover"].get("fit_signals", {}):
            if r.get("engine_version") in {"1.0", "5.9", "6.0"}:
                from .notebook import investigate

                pair = investigate(
                    self.agent,
                    r,
                    self.root,
                    lambda: self.parts("fit"),
                    lambda: self.ws.save(r),
                    lambda: self.timeout(r) or self.pause.is_set(),
                )
                if pair is None:
                    if self.pause.is_set():
                        r["status"] = "paused"
                        return
                    return step(r, "decide", "探索预算已用完，保存工作记录。")
                plan, source = pair
            else:
                plan, source = self.agent.design(
                    r, root=self.root, get_fit=lambda: self.parts("fit")
                )
        else:
            plan, source = self.agent.design(r)
        inquiry = plan.pop("inquiry", None)
        lab.update(metric=plan["metric"], margin=plan["margin"])
        t = dict(
            id="E" + str(r["round"]),
            plan=plan,
            attempts=[],
            state="已设计",
            audit=None,
            analysis="",
            diagnostics={},
            files=[],
            pilot="",
        )
        lab["trials"].append(t)
        if inquiry:
            t["inquiry"] = inquiry
            self.save(t, "inquiry", inquiry)
        self.save(t, "source", source)
        self.save(t, "design", plan)
        r["budget"].update(used=r["round"], remaining=r["rounds"] - r["round"])
        if inquiry and inquiry["action"] == "abandon":
            if plan.get("observation_only"):
                return fail(r, "本轮仅作诊断。" + inquiry["revision"], "U")
            return fail(
                r, "拟合探查后放弃该草案，未进入正式干预。" + inquiry["revision"]
            )
        if plan.get("design_review", {}).get("approved") is False:
            return fail(
                r,
                "设计修订后仍未通过独立审查，未执行。"
                + plan["design_review"]["finding"],
            )
        step(r, "code", f"{t['id']} · {plan['title']} · {plan['method_title']}")

    def code(self, r):
        t = current(r)
        source = read_json(self.root / (t["id"] + ".source.json"))
        last = t["attempts"][-1] if t["attempts"] else None
        if (
            last
            and not t["plan"].get("from_probe")
            and not any(a.get("superseded") for a in t["attempts"])
            and any(
                reason in last["error"]
                for reason in ("评分输入等价", "依赖评估批次或行顺序")
            )
        ):
            amended = self.agent.correct_design(r, t)
            last["superseded"] = t["plan"]
            self.save(t, f"v{last['version']}.superseded", t["plan"])
            t["plan"] = amended
            self.save(t, "design", amended)
            log(
                r,
                "repair_design",
                "先导中检测到等价或批次依赖，已在正式评分前重拟可执行对照，保留旧草案。",
            )
        code = self.agent.write(r, t, source)
        version = len(t["attempts"]) + 1
        t["attempts"].append(
            dict(code=code, version=version, status="待审", review="", error="")
        )
        filename = attach(t, f"{t['id']}.v{version}.py")
        project.archive_source(self.root, t, filename, code)
        t["state"] = "实现核对"
        log(r, "write_code", filename + " · " + str(len(code.splitlines())) + " 行")
        step(r, "review", f"{filename} 已生成，准备核对实现。")

    def repair(self, r, reason):
        t = current(r)
        t["attempts"][-1].update(error=reason, status="需修正")
        if len(t["attempts"]) >= MAX_VERSIONS:
            return fail(r, "未能获得满足先导契约的实现。" + reason)
        t["state"] = "修正代码"
        step(r, "code", "保留研究问题与判据，修正先导实现。" + reason)

    def review(self, r):
        t = current(r)
        a = t["attempts"][-1]
        if r.get("engine_version") in {"1.0", "5.9", "6.0"}:
            if any(
                a["code"].strip() == prev["attempts"][-1]["code"].strip()
                for prev in r["lab"]["trials"][:-1]
                if prev["attempts"]
            ):
                return self.repair(r, "代码完全重复。请落实本轮的实质改动。")
            a.update(status="待实测", review="实现已登记，交由先导计算与独立重写核验。")
            self.save(
                t,
                f"v{a['version']}.review",
                dict(kind="executable_check", code=a["code"], plan=t["plan"]),
            )
            t["state"] = "先导检验"
            return step(r, "pilot", a["review"])
        src = read_json(self.root / (t["id"] + ".source.json"))
        review_path = self.root / (t["id"] + f".v{a['version']}.review.json")
        cached = read_json(review_path) if review_path.exists() else {}
        if cached.get("code") == a["code"] and cached.get("plan") == t["plan"]:
            from .scientist import Review

            review = Review.model_validate(cached)
        else:
            review = self.agent.review(r, t, src)
        a.update(review=review.finding, status="已审")
        log(r, "review_code", review.finding)
        self.save(
            t,
            f"v{a['version']}.review",
            dict(
                **review.model_dump(),
                code=a["code"],
                plan=t["plan"],
                from_code=a.get("from_code", cached.get("from_code")),
            ),
        )
        if not review.approved:
            return self.repair(r, review.finding)
        if any(
            a["code"].strip() == prev["attempts"][-1]["code"].strip()
            for prev in r["lab"]["trials"][:-1]
            if prev["attempts"]
        ):
            return self.repair(r, "与此前源码完全一样，不能重复计作新实验。")
        t["state"] = "先导检验"
        step(r, "pilot", "实现与登记设计经模型复审，准备无标签先导检查。")

    def pilot(self, r):
        t = current(r)
        a = t["attempts"][-1]
        p = self.parts("pilot")
        name = f"v{a['version']}.pilot"
        self.save(
            t,
            name,
            dict(
                type="Prerequisite",
                role="pilot",
                seed=r["seed"],
                plan=t["plan"],
                code=a["code"],
            ),
        )
        try:
            # Emulate the largest planned batch using pilot rows only. Never inspect target inputs here.
            size = max(
                len(p["X"]),
                *r["card"]["panel_sizes"],
                r["card"]["splits"]["target"] if r["goal"] == "intervention" else 0,
            )
            rows = np.arange(size) % len(p["X"])
            raw = self.compute(r, a["code"], p["X"][rows], r["seed"])
            if r["card"].get("trainable") and set(raw) - {"gpu_peak_mb"} == {"probe"}:
                value, passed = probe(raw, t["plan"])
                if not passed:
                    t["diagnostics"] = {"probe": value}
                    t["pilot"] = (
                        f"初始测值 {value!r}，要求 {t['plan']['operator']} {t['plan']['threshold']!r}。未更新参数。"
                    )
                    self.save(
                        t,
                        name + ".result",
                        dict(
                            diagnostics=t["diagnostics"],
                            passed=False,
                            batch_check=False,
                            trained=False,
                        ),
                    )
                    return fail(r, "前提不成立。" + t["pilot"], "U")
            measure.validate(raw, p["y"][rows], r["card"])
            diagnostics, passed, detail = opening(t["plan"], raw)
            # Reorder and remove rows. A train-only transformation must not depend on evaluation peers.
            ids = np.arange(len(p["X"]) - 1, -1, -1)
            if len(ids) > 1:
                ids = ids[: max(1, len(ids) // 2)]
            smaller = self.compute(r, a["code"], p["X"][ids], r["seed"])
            for k in measure.ARMS:
                if (
                    k not in smaller
                    or smaller[k].shape != raw[k][ids].shape
                    or not np.allclose(raw[k][ids], smaller[k], atol=1e-7, rtol=1e-5)
                ):
                    raise ValueError(
                        f"{k} 的结果依赖评估批次或行顺序。所有拟合和随机化必须限定在训练集。"
                    )
            if not np.isclose(probe(smaller, t["plan"])[0], diagnostics["probe"]):
                raise ValueError("前提测量随评估批次变化，应仅基于拟合集。")
            agreement = None
            if passed and len(p["X"]) > 1:
                # Use just a few pilot examples. The check sees no evaluation targets.
                sample = ids[:12]
                path = attach(t, f"{t['id']}.v{a['version']}.independent.py")
                for attempt in range(2):
                    second = self.agent.independent(r, t)
                    project.archive_source(self.root, t, path, second)
                    try:
                        check = self.compute(r, second, p["X"][sample], r["seed"])
                        probe(check, t["plan"])
                        break
                    except (ValueError, sandbox.SandboxError) as exc:
                        if not self.available(r)["available"]:
                            raise ModelUnavailable(
                                "隔离环境不可用，请检查 Docker 或远程连接。"
                            ) from None
                        issue = (
                            "独立实现未能计算前提和预测。"
                            if isinstance(exc, sandbox.SandboxError) and r["upload"]
                            else str(exc)[:260]
                        )
                        if attempt:
                            return fail(
                                r, "独立先导实现两次无法执行，尚未评分。" + issue
                            )
                        log(
                            r,
                            "independent_code",
                            "独立实现单独重写，主程序与设计不变。" + issue,
                        )
                        project.archive_source(
                            self.root,
                            t,
                            attach(t, path.replace(".py", ".failed.py")),
                            second,
                        )
                left = {k: raw[k][sample] for k in measure.ARMS}
                left["probe"] = raw["probe"]
                if any(k not in check for k in measure.ARMS):
                    raise ValueError("独立实现未返回三组预测。")
                errors = equivalence(left, check, r["card"]["task"])
                agreement = dict(rows=len(sample), maximum_error=errors, source=path)
                log(
                    r,
                    "independent_code",
                    f"{len(sample)} 个先导输入上三组输出与前提测值均与独立实现相符。",
                )
        except (ValueError, sandbox.SandboxError) as exc:
            if (
                isinstance(exc, sandbox.SandboxError)
                and not self.available(r)["available"]
            ):
                raise ModelUnavailable(
                    "本机隔离环境不可用，请恢复 Docker 后继续。"
                ) from None
            err = str(exc)[:480]
            if r.get("torch_project") and isinstance(exc, sandbox.SandboxError):
                from .takeover import safe_error

                if r.get("use_native"):
                    from .native import explain

                    save_json(
                        self.root / "private" / (t["id"] + "." + name + ".error.json"),
                        dict(error=str(exc)[:480]),
                    )
                    err = explain(exc, "")
                else:
                    err = safe_error(exc)
            elif r["upload"] and isinstance(exc, sandbox.SandboxError):
                err = err.split(":", 2)[0:2]
                err = (
                    ":".join(err)
                    if len(err) == 2 and err[0] == "experiment.py"
                    else "自带数据的执行错误，请检查数组和数据类型。"
                )
            self.save(t, name + ".result", dict(error=err))
            return self.repair(r, err)
        t["diagnostics"] = diagnostics
        t["pilot"] = detail + (
            " 三组预测经删行与逆序复验。"
            if len(p["X"]) > 1
            else " 仅有一个先导样本，无法验证删行不变性。"
        )
        if agreement:
            t["pilot"] += (
                f" 独立照式编程在 {agreement['rows']} 行上的三组输出及前提测值一致。"
            )
        if len(p["X"]) < 2:
            return fail(r, t["pilot"], "U")
        self.save(
            t,
            name + ".result",
            dict(
                diagnostics=diagnostics,
                passed=passed,
                batch_check=True,
                independent=agreement,
                load_rows=size,
                distinct_rows=len(p["X"]),
            ),
        )
        log(r, "pilot", t["pilot"])
        if not passed:
            return fail(r, "实测前提不成立，未启动正式评分。" + detail, "U")
        a["status"] = "先导通过"
        t["state"] = "先导通过"
        step(r, "freeze", t["pilot"])

    def freeze(self, r):
        t = current(r)
        role = "target" if t["id"] == "T1" else f"diagnosis-{r['round']}"
        frozen(
            self.root,
            t,
            r["dataset"],
            r["seed"],
            role,
            self.parts(role)["index"].tolist(),
            1 if role == "target" else r["card"]["panels"],
        )
        t["state"] = "已登记"
        step(
            r,
            "execute",
            f"{t['id']} 已登记源码、数据角色、对照、效应阈值和独立复算规则。",
        )

    def verify_record(self, r, t, p):
        target = t["id"] == "T1"
        role = "target" if target else f"diagnosis-{r['round']}"
        family = 1 if target else r["card"]["panels"]
        if not (
            p["role"] == role
            and p["id"] == t["id"]
            and p["family_size"] == family
            and p["seed"] == r["seed"]
            and p["replicates"] == measure.replicates(family)
            and p["plan"] == t["plan"]
            and p["code"] == t["attempts"][-1]["code"]
            and p["indices"] == read_json(self.root / "roles.json")[role]
        ):
            return False
        source = t.get("from") if target else t["id"]
        version = t["attempts"][-1]["version"]
        if (
            p["dataset"] != r["dataset"]
            or p["probe"] != t["diagnostics"]["probe"]
            or p["version"] != version
            or p["plan"] != read_json(self.root / f"{source}.design.json")
            or p["code"].replace("\r\n", "\n")
            != (self.root / f"{source}.v{version}.py").read_text("utf8")
        ):
            return False
        if target:
            parent = next(
                (x for x in r["lab"]["trials"] if x["id"] == r["lab"]["selected"]), None
            )
            return bool(
                parent
                and qualified(parent["audit"])
                and parent["id"] == p["source"]
                and parent["plan"] == p["plan"]
                and parent["attempts"][-1]["code"] == p["code"]
            )
        return True

    def execute(self, r):
        t = current(r)
        protocol = read_json(self.root / (t["id"] + ".protocol.json"))
        if not self.verify_record(r, t, protocol):
            return fail(r, "执行前发现登记的协议、数据角色或实现不一致。")
        role = protocol["role"]
        batch = self.parts(role)
        roles = read_json(self.root / "roles.json")
        if batch["index"].tolist() != protocol["indices"] or any(
            set(protocol["indices"]).intersection(rows)
            for label, rows in roles.items()
            if label != role
        ):
            return fail(r, "评估批次与登记分组不一致或角色重叠。")
        filename = t["id"] + ".outputs.npz"
        path = self.root / filename
        if r.get("resources") and (
            read_json(self.root / "brief.json")["resources"] != r["resources"]
            or read_json(self.root / "task-v1.json") != r["card"]
        ):
            return fail(r, "运行资源或任务卡偏离立项记录。")
        if not path.exists():
            if not self.available(r)["available"]:
                raise ModelUnavailable("请恢复本地 Docker 后继续。")
            # A completed target can only be re-read. If delivery failed, never silently retry that exposure.
            if role == "target":
                marker = self.root / "target.started.json"
                if marker.exists():
                    return fail(r, "留出试验已启动但没有完整产物，本次不重复访问。")
                r["budget"]["holdout_used"] = True
                save_json(marker, dict(time=timestamp(), protocol=t["id"]))
                self.ws.save(r)
            try:
                raw = self.compute(
                    r, protocol["code"], batch["X"], protocol["seed"], formal=t
                )
            except (ValueError, sandbox.SandboxError) as exc:
                return fail(
                    r,
                    "已登记程序运行失败，本次不再修改。"
                    + (str(exc)[:190] if not r["upload"] else "自带数据执行错误。"),
                )
            try:
                opening(protocol["plan"], raw)
            except ValueError as exc:
                return fail(r, "正式输出不符合已登记契约。" + str(exc))
            scratch = path.with_suffix(".tmp.npz")
            np.savez(scratch, **raw)
            scratch.replace(path)
        attach(t, filename)
        t["state"] = "独立复算"
        log(r, "execute", f"{t['id']} · {role} · {filename}")
        step(
            r, "audit", f"{t['id']} 已保存未经评分的原始输出，独立读取登记条件并复算。"
        )

    def audit(self, r):
        t = current(r)
        p = read_json(self.root / (t["id"] + ".protocol.json"))
        if not self.verify_record(r, t, p):
            return fail(r, "评估角色、实现或校正范围与登记不一致。")
        batch = self.parts(p["role"])
        plan = p["plan"]
        with np.load(self.root / (t["id"] + ".outputs.npz"), allow_pickle=False) as f:
            raw = dict(f)
        try:
            value, passed = probe(raw, plan)
            if not passed or not np.isclose(value, p["probe"]):
                return fail(r, "正式运行与先导前提不一致。")
        except ValueError as exc:
            return fail(r, str(exc))
        if (
            not np.array_equal(batch["index"], p["indices"])
            or p["plan"] != t["plan"]
            or p["code"] != t["attempts"][-1]["code"]
        ):
            return fail(r, "批次或实现与事前登记不一致。")
        occupied = set()
        for earlier in r["lab"]["trials"]:
            if earlier is t:
                break
            file = self.root / (earlier["id"] + ".protocol.json")
            if file.exists():
                occupied.update(read_json(file)["indices"])
        occupied.update(self.parts("fit")["index"].tolist())
        occupied.update(self.parts("pilot")["index"].tolist())
        if occupied.intersection(p["indices"]):
            return fail(r, "数据角色重叠，本次结果不能作为独立证据。")
        result = measure.audit(
            raw,
            batch["y"],
            r["card"],
            plan["metric"],
            plan["margin"],
            p["seed"],
            target=p["role"] == "target",
            X_eval=batch["X"],
            family_size=p["family_size"],
        )
        result["checks"][:0] = [
            dict(
                name="数据角色独立",
                passed=True,
                detail="未与拟合、先导和已观察的审计批次重合。",
            ),
            dict(name="实现与前提", passed=True, detail=t["pilot"]),
        ]
        outcome(r, t, result)
        self.save(t, "audit", result)

    def reflect(self, r):
        t = current(r)
        lab = r["lab"]
        response = self.agent.interpret(r, t)
        t["analysis"] = response.interpretation
        t["alternative"] = response.alternative
        t["next_question"] = response.next_question
        lab.update(
            analysis=response.interpretation,
            limits=response.alternative,
            next_question=response.next_question,
            stop=response.stop,
        )
        self.save(t, "analysis", response.model_dump())
        continuity.record(r, t)
        if t.get("inquiry", {}).get("workspace_version") and t["id"].startswith("E"):
            from .notebook import remember

            q = t["inquiry"]
            self.save(t, "inquiry", q)
            remember(self.root, r, t)
        brief = response.save_summary(r, t)
        step(r, "finish" if t["id"] == "T1" else "decide", brief)
        if r.get("research_mode") == "guided" and t["id"] != "T1" and not t.get("guided_shown"):
            t["guided_shown"] = True
            r.update(status="paused", summary="阶段结果已保留。可按原计划推进，或另开研究分支。")

    def decide(self, r):
        lab = r["lab"]
        if self.timeout(r):
            reason = "探索计时预算用完。"
        elif r["budget"]["remaining"] <= 0:
            reason = "已达到诊断轮次上限。"
        elif len(lab["trials"]) >= r["card"]["panels"]:
            reason = "独立诊断批次已用完。"
        elif r.get("research_mode") == "quick":
            reason = "快速验证已完成一次诊断。"
        elif (r.get("research_mode") == "autonomous" and lab["trials"] and
              qualified(lab["trials"][-1]["audit"]) and not r.get("followed_support")):
            r["followed_support"] = True
            lab.update(stop=False,next_question=lab.get("next_question") or "已有性能收益，哪个竞争解释尚未排除？据实设计能区分它们的下一项实验。")
            r["round"] += 1
            return step(r, "search", lab["next_question"])
        elif lab.get("stop") or not lab.get("next_question"):
            reason = "研究员已收束本任务。"
        else:
            r["round"] += 1
            return step(r, "search", lab["next_question"])
        r["budget"]["stop"] = reason
        candidates = [
            t for t in lab["trials"] if t.get("audit") and qualified(t["audit"])
        ]
        if not candidates:
            return step(r, "finish", reason + "没有满足全部功能条件的干预候选。")

        def quality(t):
            if r.get("engine_version") != "1.0":
                return next(c["low"] for c in t["audit"]["comparisons"] if c["against"]=="reference")
            return min(c["low"] for c in t["audit"]["comparisons"])

        choice = max(candidates, key=quality)
        lab["selected"] = choice["id"]
        if r["goal"] != "intervention":
            return step(r, "finish", reason + "仅诊断，不使用独立留出数据。")
        action = dict(
            id="D1",
            source=choice["id"],
            operation=choice["plan"]["adaptation"],
            status="pending",
            scope=r["dataset"],
            invariants="固定拟合数据、代码、随机种子与下界判据，替换评估批次。",
        )
        r["directions"].append(action)
        target = lab["target"] = deepcopy(choice)
        r["executive_summary"] = {}
        target.update(
            id="T1",
            state="预备验证",
            audit=None,
            analysis="",
            executive_summary={},
            alternative="",
            next_question="",
            files=[],
            attempts=[target["attempts"][-1]],
        )
        target["from"] = choice["id"]
        step(
            r,
            "freeze",
            reason + f"选中 {choice['id']}，仅替换评估批次，进行一次独立试验。",
        )

    def finish(self, r):
        lab = r["lab"]
        source = next((t for t in lab["trials"] if t["id"] == lab["selected"]), None)
        chosen = (
            lab["target"] or source or (lab["trials"][-1] if lab["trials"] else None)
        )
        r["executive_summary"] = chosen.get("executive_summary", {}) if chosen else {}
        if chosen:
            lab.update(
                analysis=chosen["analysis"], limits=chosen.get("alternative", "")
            )
        prefix = (
            "独立验证通过。"
            if r["validated"]
            else "独立验证未通过。"
            if lab["target"]
            else ""
        )
        r["conclusion"] = prefix + (
            chosen["id"] + " · " + chosen["audit"]["summary"]
            if chosen
            else r["budget"]["stop"]
        )
        limited = [
            x["id"]
            for x in lab["trials"]
            if x != chosen and x["audit"]["direction"] == -1
        ]
        if limited:
            r["conclusion"] += " 另有 " + "、".join(limited) + " 的结果限制了相应假设。"
        step(r, END, r["conclusion"])
        r.update(status="completed", finished_at=timestamp())

    def advance(self, name):
        def run_node(state):
            r = state["run"]
            if self.pause.is_set():
                r["status"] = "paused"
            else:
                self.active = monotonic()
                r.update(stage=name, status="running", summary=TITLES[name], error=None)
                self.ws.save(r)
                count_time = not r["budget"].get("stop")
                try:
                    getattr(self, name)(r)
                except ModelUnavailable as exc:
                    r.update(
                        status="paused",
                        error=str(exc),
                        summary="进度已保存，恢复后从当前步骤继续。",
                    )
                if count_time:
                    b = r["budget"]
                    b["active_seconds"] = round(
                        b["active_seconds"] + monotonic() - self.active, 4
                    )
                t = current(r) if r["lab"]["trials"] else None
                if t and t["audit"] and t["id"] + ".audit.json" not in t["files"]:
                    self.save(t, "audit", t["audit"])
            self.ws.save(r)
            return {"run": r}

        return run_node

    def run(self, r):
        if r.get("lab", {}).get("kind") == "autonomous":
            from .repoagent import ProjectAgent
            return ProjectAgent(self.ws,self.kb,r,self.pause,client=self.agent.client).run()
        graph = StateGraph(State)

        def route(s):
            return END if s["run"]["status"] == "paused" else s["run"]["next"]

        for name in TITLES:
            graph.add_node(name, self.advance(name))
        for name in [START, *TITLES]:
            graph.add_conditional_edges(name, route, [*TITLES, END])
        return graph.compile().invoke(
            {"run": r}, {"recursion_limit": 20 * r["rounds"] + 25}
        )["run"]
