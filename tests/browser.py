"""Offline desktop end-to-end test. Run 'python tests/browser.py' after a web build."""
import os
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from threading import Thread
import time
from zipfile import ZipFile

import numpy as np
from playwright.sync_api import sync_playwright, expect
from sklearn.datasets import load_digits
import uvicorn

from autorerep.local import ROOT, Workspace
from autorerep.server import create_app


def initialize(page):
    with page.expect_response("**/api/initialize", timeout=30000) as pending:
        page.get_by_text("初始化模型", exact=True).click()
    response = pending.value
    assert response.ok, response.text()
    expect(page.locator(".net-canvas .block")).to_have_count(5)
    expect(page.locator(".vl-source")).to_contain_text("图中不含留出样本")
    return response.json()["id"]


def start(page, run_id, ws):
    page.get_by_text("开始研究", exact=True).click()
    page.wait_for_url("**/#run/" + run_id + "*")
    expect(page.locator(".run-status.completed")).to_be_visible(timeout=30000)
    expect(page.get_by_role("tab", name="研究首页")).to_have_attribute("aria-selected", "true")
    run = ws.load(run_id)
    assert run["mode"] == "offline" and run["usage"]["requests"] == 0
    assert run["status"] == "completed" and run["validated"] == ["D1"]
    expect(page.locator(".overview .score-line")).to_have_count(3)
    expect(page.locator(".overview .headline")).to_contain_text("E2A")


def inspect_space(page):
    expect(page.locator(".net-canvas .tiles")).to_have_count(5)
    expect(page.locator(".net-canvas .arrow")).to_have_count(4)
    page.get_by_text("查看这层的样本分布", exact=True).click()
    orbit = page.locator(".orbit")
    expect(orbit.locator("circle")).to_have_count(359)
    position = orbit.locator("[data-index]").first.get_attribute("cx")
    orbit.locator("svg").first.press("ArrowRight")
    expect(orbit.locator("[data-index]").first).not_to_have_attribute("cx", position)
    orbit.locator(".camera button").nth(1).click()
    expect(orbit.locator(".camera")).to_contain_text("120%")
    orbit.locator(".camera button").last.click()
    expect(orbit.locator(".camera")).to_contain_text("100%")
    orbit.locator(".neighbors").click()
    expect(orbit.locator(".neighbors")).to_have_attribute("aria-pressed", "true")
    page.locator(".space-tabs").get_by_text("通道", exact=True).click()
    expect(page.locator(".parallel .channel")).to_have_count(16)
    page.locator(".expand").click()
    expect(page.locator(".ant-modal .parallel")).to_be_visible()
    page.locator(".ant-modal .expand").click()
    expect(page.locator(".ant-modal")).to_be_hidden()
    page.locator(".space-tabs").get_by_text("2D", exact=True).click()
    expect(page.locator(".plane circle")).to_have_count(359)


def inspect_visuals(page):
    page.get_by_role("tab", name="可视化实验室").click()
    lab = page.locator(".vis-lab")
    expect(lab.locator(".vl-exp")).to_contain_text("E1")  # The selected trial, even when E2 finished last.
    lab.locator(".vl-exp").click()
    options = page.locator(".ant-select-dropdown:visible .ant-select-item-option-content")
    expect(options).to_have_count(3)  # Initial model and two diagnostics, never the holdout.
    options.filter(has_text="E2").click()
    expect(lab.locator(".vl-exp")).to_contain_text("E2")
    lab.locator(".vl-exp").click()
    options.filter(has_text="E1").click()
    expect(lab.locator(".vl-exp")).to_contain_text("E1")
    lab.locator(".vl-tabs").get_by_text("层表征", exact=True).click()
    lab.locator(".rebuild").get_by_text("重建", exact=True).click()
    expect(lab.locator(".orbit circle")).to_have_count(359)
    sample = lab.locator(".orbit circle").last
    chosen = sample.get_attribute("data-index")
    sample.click()
    expect(lab.locator(".vl-aside .sample")).to_contain_text("#" + chosen)
    lab.get_by_text("数学方法", exact=True).click()
    expect(lab.locator(".matrix span")).to_have_count(48 * 24)
    lab.get_by_text("算法步骤", exact=True).click()
    expect(lab.locator(".algorithm .katex")).to_be_visible()
    lab.get_by_text("固定读出", exact=True).click()
    expect(lab.locator(".shapes")).to_contain_text("类别概率")
    lab.get_by_text("表征变化", exact=True).click()
    lab.get_by_text("变换前", exact=True).click()
    expect(lab.get_by_role("slider")).to_have_attribute("aria-valuenow", "0")
    lab.get_by_text("变换后", exact=True).click()
    lab.locator(".plane circle").last.click()
    expect(lab.locator(".bars.paired .prob-row")).to_have_count(10)


def inspect_graph(page):
    tab = page.get_by_role("tab", name="证据图谱")
    tab.click()
    graph = page.locator(".ev-board")
    expect(graph.locator(".ev-audit")).to_have_count(2)
    expect(graph.locator(".ev-revision")).to_contain_text("同维比较")
    expect(graph.locator(".ev-direction")).to_contain_text("依据 E1 · H1")
    expect(graph.locator(".ev-result")).to_contain_text("干预验证通过")
    graph.get_by_label("全屏查看").click()
    scale = graph.locator(".ev-value").inner_text()
    graph.get_by_label("放大", exact=True).click()
    expect(graph.locator(".ev-value")).not_to_have_text(scale)
    graph.get_by_label("重新居中").click()
    graph.get_by_label("退出全屏").click()
    for node, hypothesis in (("H1", "H1"), ("revision-H2", "H2")):
        tab.click()
        graph.locator(f'[data-id="{node}"]').click()
        page.get_by_text(f"查看假设 {hypothesis}", exact=True).click()
        expect(page.get_by_role("tab", name="假设与方法")).to_have_attribute("aria-selected", "true")
        expect(page.locator("#hyp-" + hypothesis)).to_be_in_viewport()
    for evidence, hypothesis in (("E2", "H2"), ("E2A", "H1")):
        tab.click()
        graph.locator(f'[data-id="{evidence}"]').click()
        expect(page.locator(".ev-check").first).to_be_visible()
        page.get_by_text("查看实验与审计", exact=True).click()
        expect(page.get_by_role("tab", name="实验与审计")).to_have_attribute("aria-selected", "true")
        chosen = page.locator(".subnav .ant-btn-primary")
        expect(chosen).to_contain_text(evidence + " ·")
        expect(chosen).to_contain_text(hypothesis)
    page.locator(".class-distribution summary").click()
    expect(page.locator(".class-distribution tbody tr.ant-table-row")).to_have_count(10)


def inspect_library(page):
    page.get_by_role("tab", name="证据图谱").click()
    page.locator('[data-id="route-H1"]').click()
    page.locator(".ev-info dd button").first.click()
    expect(page.locator(".kb-article")).to_be_visible()
    expect(page.locator(".ant-drawer-title:visible")).to_contain_text("M-F03-006")
    page.keyboard.press("Escape")
    expect(page.locator(".kb-detail")).to_be_hidden()
    page.get_by_role("button", name="方法知识库", exact=True).click()
    expect(page.locator(".surface canvas")).to_be_visible(timeout=10000)
    page.get_by_label("搜索知识库").fill("M-F03-006")
    page.locator(".directory .entry-row").filter(has_text="M-F03-006").first.click()
    expect(page.locator(".kb-article")).to_be_visible()
    page.get_by_role("tab", name="关联条目").click()
    expect(page.locator(".kb-detail .entry-row").first).to_be_visible()
    page.keyboard.press("Escape")
    page.get_by_role("button", name="本地设置", exact=True).click()
    expect(page.locator(".prefs")).to_be_visible()
    page.keyboard.press("Escape")


def export(page, label):
    page.locator(".toolbar").get_by_text("导出").click()
    with page.expect_download() as download:
        page.get_by_text(label).click()
    return download.value.path()


def inspect_history(page, initial):
    shelf = page.locator(".shelf")
    entry = shelf.locator("a.open")
    preview = shelf.locator(".project-reading")
    groups = shelf.get_by_label("项目分组")
    expect(shelf).to_be_visible()
    expect(entry).to_have_count(1)
    expect(entry).to_have_attribute("href", "#run/" + initial)
    preview.get_by_text("归档", exact=True).click()
    expect(entry).to_have_count(0)
    groups.get_by_role("button", name="归档").click()
    expect(entry).to_have_attribute("href", "#run/" + initial)
    preview.get_by_text("恢复", exact=True).click()
    expect(entry).to_have_count(0)
    groups.get_by_role("button", name="全部项目").click()
    expect(entry).to_have_attribute("href", "#run/" + initial)
    entry.click()
    page.wait_for_url("**/#run/" + initial)
    expect(page.locator(".run-status.completed")).to_be_visible()
    expect(page.locator(".overview .headline")).to_contain_text("E2A")


def exercise(page, address, data, ws):
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    # The default new-study page now opens the autonomous project intake.
    page.goto(address + "/#new/compression")
    page.get_by_text("导入说明", exact=True).click()
    expect(page.locator(".ant-drawer-body:visible")).to_contain_text("nn.Sequential")
    page.keyboard.press("Escape")
    expect(page.locator(".ant-drawer-body:visible")).to_have_count(0)
    page.locator(".samples button").first.click()
    page.locator(".materials .ant-select").click()
    page.locator(".ant-select-dropdown:visible").get_by_text("示例 · Digits", exact=True).click()
    page.locator('[data-objective="focused"]').click()
    page.get_by_text("实验配置", exact=True).click()
    page.locator(".prefs .ant-select").first.click()
    page.locator(".ant-select-dropdown:visible").get_by_text("离线", exact=True).click()
    page.get_by_text("完成配置", exact=True).click()
    initial = initialize(page)
    inspect_space(page)
    page.get_by_text("预测概率", exact=True).click()
    expect(page.locator(".prob-row")).to_have_count(10)
    page.get_by_label("下一个样本").click()
    expect(page.locator(".choose")).to_contain_text("2 / 359")
    start(page, initial, ws)
    inspect_visuals(page)
    inspect_graph(page)
    page.get_by_role("tab", name="运行轨迹").click()
    expect(page.locator(".journal")).to_contain_text("离线模式未请求模型")
    page.locator(".journal .event").first.click()
    expect(page.locator(".ant-drawer-body pre:visible")).to_contain_text("D1")
    page.keyboard.press("Escape")
    report = export(page, "研究报告 · Markdown").read_text(encoding="utf-8")
    assert "D1 ← H1" in report and "E2A · V" in report
    with ZipFile(export(page, "完整实验记录 · ZIP")) as archive:
        assert archive.read("report.md").decode("utf-8") == report
        assert {"E1.plan.json", "E2.plan.json", "E2A.plan.json", "run.json"} <= set(archive.namelist())
    inspect_library(page)
    page.locator(".recent button").first.click()
    page.set_viewport_size({"width": 1120, "height": 740})
    page.locator(".fold").click()
    expect(page.locator(".app-shell")).to_have_class("app-shell folded")
    page.set_viewport_size({"width": 1440, "height": 920})
    page.get_by_label("更多操作").click()
    page.get_by_text("复用研究配置", exact=True).click()
    page.locator(".materials .ant-select").click()
    page.locator(".ant-select-dropdown:visible").get_by_text("自有数据", exact=True).click()
    # Re-import the original row partition together with the fitted checkpoint.
    model = ws.home / "weights.npz"
    with np.load(ws.folder(initial) / "model.npz") as fitted, np.load(ws.folder(initial) / "target.npz") as target:
        np.savez(model, **{k: fitted[k] for k in ("input_weights", "input_bias", "W", "b")})
        x, y = load_digits(return_X_y=True)
        np.savez(data, X=x / 16., y=y, seed=ws.load(initial)["seed"], train_idx=fitted["train_ids"],
                 diagnosis_idx=fitted["diag_ids"], test_idx=target["ids"])
    code = ws.home / "digits_model.py"
    code.write_text("from torch import nn\nmodel = nn.Sequential(nn.Linear(64, 48), nn.ReLU(), nn.Linear(48, 10))\n")
    for title, file in (("数据文件", data), ("模型权重", model), ("模型代码", code)):
        page.locator(".material").filter(has_text=title).locator("input[type=file]").set_input_files(file)
        expect(page.locator(".material-row.set").get_by_text(file.name, exact=True)).to_be_visible()
    imported = initialize(page)
    expect(page.locator(".ready-strip")).to_contain_text("权重已载入")
    page.get_by_text("查看代码结构", exact=True).click()
    expect(page.get_by_text("结构匹配", exact=True)).to_be_visible()
    page.keyboard.press("Escape")
    start(page, imported, ws)
    # Reusing a completed study must not silently refit or reshuffle the input.
    for filename, fields in (
        ("model.npz", ("input_weights", "input_bias", "W", "b", "train_ids", "diag_ids")),
        ("target.npz", ("ids",)),
    ):
        with np.load(ws.folder(initial) / filename) as original, np.load(ws.folder(imported) / filename) as copy:
            for field in fields:
                np.testing.assert_array_equal(copy[field], original[field])
    page.locator(".toolbar .icon-button").click()
    page.get_by_text("删除研究", exact=True).click()
    page.locator(".ant-modal-confirm-btns .ant-btn-dangerous").click()
    inspect_history(page, initial)
    assert not errors, errors


def loopback_socket():
    # Some Windows ephemeral ranges include ports refused by Chrome (e.g. 1720).
    # Keep the bound socket open until the server takes ownership.
    sock = socket.socket()
    for port in range(49152, 49216):
        try:
            sock.bind(("127.0.0.1", port))
            return sock
        except OSError:
            continue
    sock.close()
    raise OSError("No available local browser test port in the range 49152–49215")


def main():
    if not (ROOT / "web/dist/index.html").is_file():
        raise SystemExit("Build web/dist first.")
    with TemporaryDirectory() as temp, loopback_socket() as sock, sync_playwright() as playwright:
        ws = Workspace(temp)
        ws.update(dict(api_key="", kb_path="", mode="offline"))
        data = Path(temp) / "digits.npz"
        address = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(create_app(ws), log_level="warning"))
        thread = Thread(target=server.run, kwargs=dict(sockets=[sock]), daemon=True)
        thread.start()
        try:
            while thread.is_alive() and not server.started:
                time.sleep(.02)
            browser = playwright.chromium.launch(channel=os.getenv("AUTOREREP_BROWSER", "chrome"))
            try:
                page = browser.new_page(viewport={"width": 1440, "height": 920})
                page.set_default_timeout(8000)
                exercise(page, address, data, ws)
                print("Offline desktop integration passed (Digits, visualization, evidence, audit, export, KB, imports, history).")
            finally:
                browser.close()
        finally:
            server.should_exit = True
            thread.join(timeout=15)


if __name__ == "__main__":
    main()
