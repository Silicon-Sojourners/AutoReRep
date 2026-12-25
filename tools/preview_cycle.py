"""Verify live evidence navigation, desktop layout and readouts. No synthetic studies."""

import argparse
import json
import re
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def preview_gallery(page, study, route, go, save):
    probes = [
        e for e in study["evidence"] if e.get("performance") and e.get("task_scores")
    ]
    trials = [
        e
        for e in study["evaluations"]
        if e.get("reviewed") and e.get("verdict") != "invalid" and e.get("scores")
    ]
    if study.get("retired") or not (probes or trials):
        return
    go(route + "/gallery")
    replay = page.locator(".gallery-batches .sample-replay")
    article = replay.locator("article:not(.loading)")
    expect(article).to_be_visible(timeout=15000)
    save("gallery")
    for panel in probes + trials:
        key = panel["id"]
        go(route + "/gallery/" + key)
        expect(
            page.locator(".gallery-batches .ant-select-selection-item")
        ).to_contain_text(key + " ·")
        expect(article).to_be_visible(timeout=15000)
        selector = {
            "psnr": ".images canvas",
            "neg_log_loss": ".classification tbody",
            "accuracy": ".classification tbody",
            "neg_mae": ".series polyline",
        }
        metric = panel.get("scoring", panel.get("metric"))
        if metric in selector:
            expect(article.locator(selector[metric]).first).to_be_visible()
        save("gallery-" + key)
        if panel["n"] > 1:
            current = int(replay.locator(".pagination input").input_value())
            target = current if current < panel["n"] else current - 2
            next_url = f"/samples/{key}?index={target}"
            with page.expect_response(
                lambda r, suffix=next_url: r.url.endswith(suffix)
            ) as second:
                if replay.locator(".sample-strip button").count() > target:
                    replay.locator(".sample-strip button").nth(target).click()
                else:
                    replay.locator(".pagination .ant-pagination-next").click()
            assert second.value.ok and second.value.json()["index"] == target
            expect(article).to_be_visible(timeout=15000)
        if replay.locator(".ant-segmented-item").count() > 1:
            replay.locator(".ant-segmented-item").nth(1).click()
            expect(replay.locator(".ant-segmented-item").nth(1)).to_have_class(
                re.compile("ant-segmented-item-selected")
            )
            save("gallery-" + key + "-controls")


def read_study(client, base, rid):
    """Match the workbench's native-first choice for runs in both stores."""
    result = client.get(base + "api/runs/" + rid, max_redirects=0)
    if result.status == 404:
        result = client.get(base + "api/projects/runs/" + rid, max_redirects=0)
    if not result.ok:
        raise ValueError(f"Cannot read study {rid} (HTTP {result.status})")
    study = result.json()
    if study.get("id") != rid:
        raise ValueError("Unexpected study ID returned by local service")
    return study


def is_notebook(study):
    if study.get("project"):
        return False
    if study.get("engine") == "openlab":
        return True
    raise ValueError("Expected an OpenLab or project study")


def allowed_request(base, request):
    return request.method == "GET" and request.url.startswith(base)


def preview_notebook(page, route, go, save):
    for name in (
        "overview",
        "hub",
        "visual",
        "evidence",
        "gallery",
        "design",
        "trace",
        "code",
    ):
        section = {"trace": "design", "gallery": "evidence"}.get(name, name)
        go(
            route + "/" + name,
            f'.ol-run [role="tab"][aria-selected="true"][id$="-{section}"]',
        )
        if name == "gallery":
            page.locator(".gallery").first.wait_for()
            page.locator(".gallery .wait").wait_for(state="hidden")
        save(name)


def preview_registered(page, study, route, go, save):
    """Check the real, persisted selection, then follow it to the scored samples."""
    recorded = study["study_results"]
    if study["status"] == "completed":
        page.locator(".desk .title-head button:has(.anticon-history)").click()
        page.locator(".replay-body").wait_for()
        save("replay")
        page.locator(".replay-body nav button").last.click()
        page.locator(".replay-body .paths").wait_for()
        save("replay-end")
        page.locator(".replay-body .paths button").first.click()
        page.locator(".replay-body").wait_for(state="hidden")
    go(route + "/hub", ".research-hub")
    for trial in recorded["trials"]:
        page.locator(f'.research-hub [data-node="{trial["id"]}"]').wait_for()
    save("hub")
    if recorded.get("selected"):
        page.locator(f'.research-hub [data-node="{recorded["selected"]}"]').click()
        page.locator(".hub-detail .proposal").wait_for()
        save("selection")
        page.keyboard.press("Escape")
        page.locator(".hub-detail").wait_for(state="hidden")
    for name, selector in (
        ("visual", ".study-visual"),
        ("evidence", ".recorded"),
        ("design", ".view-design"),
        ("trace", ".trace-feed"),
        ("code", ".code-lab"),
    ):
        go(route + "/" + name, selector)
        save(name)
    if recorded.get("sample_count"):
        go(route + "/gallery", ".research-samples")
        for index in range(min(recorded["sample_count"], 2)):
            if index:
                page.locator(".research-samples .ant-pagination-next").click()
            image = page.locator(
                f'.research-samples img[src$="/{index}.png"]:not(.pending)'
            )
            image.wait_for()
            if not image.evaluate(
                "async img=>{await img.decode();return img.naturalWidth>0}"
            ):
                raise AssertionError(f"Sample {index} did not load")
            save("gallery" if index == 0 else "gallery-next")


def preview_project(page, study, route, go, save):
    go(route + "/overview", ".desk .home")
    expect(page.locator(".desk .title-head a[download]")).to_have_attribute(
        "href", re.compile(re.escape(study["id"]))
    )
    save("overview")
    if study.get("study_results"):
        preview_registered(page, study, route, go, save)
        return
    if study["project"].get("pretrained", {}).get("baseline"):
        page.locator(".original-model summary").first.click()
        expect(page.locator(".original-model .loaded").first).to_be_visible()
        save("checkpoint")
    ids = [p["id"] for p in study.get("evidence", []) if p["kind"] == "hypothesis"]
    go(route + "/hub", ".research-hub")
    nodes = page.locator("button.point")
    if study.get("hypotheses") or ids:
        expect(nodes.first).to_be_visible()
    for key in ids:
        expect(nodes.filter(has_text=key).first).to_be_visible()
    save("hub")
    signals = [e for e in study.get("evidence", []) if e.get("performance")]
    if signals:
        dimensions = page.locator(".findings button.dimension")
        expect(dimensions).to_have_count(3)
        dimensions.first.click()
        expect(page.locator(".hub-detail .probe-signal").first).to_be_visible()
        save("signal")
        page.keyboard.press("Escape")
        page.wait_for_timeout(400)
    if study.get("routes"):
        hypothesis = study["routes"][-1]["hypothesis"]
        nodes.filter(has_text=hypothesis).first.click()
        page.locator(".method-detail .round[open] .method summary").first.click()
        source = page.locator(".method-detail .method[open] .origin").first
        expect(source).to_be_visible()
        source.scroll_into_view_if_needed()
        save("methods")
        page.keyboard.press("Escape")
        page.wait_for_timeout(400)
    if ids:
        nodes.filter(has_text=ids[-1]).first.click()
        page.locator(".hub-detail").first.wait_for()
        save("measurement")
        page.keyboard.press("Escape")
        page.wait_for_timeout(400)
    for trial in study["evaluations"] if "evidence" in study else ():
        if not trial.get("comparisons"):
            continue
        nodes.filter(has_text=trial["id"]).first.click()
        block = page.locator(".hub-detail .intervention .trial-gain")
        expect(block).to_be_visible()
        assert block.evaluate(
            "e=>parseFloat(getComputedStyle(e).fontSize)<20 && e.offsetHeight<225"
        )
        expect(page.locator(".hub-detail .intervention .test").first).to_be_visible()
        if trial.get("guard_checks") and trial.get("by_arm"):
            expect(page.locator(".hub-detail .guard-values").first).to_be_visible()
        save("intervention-" + trial["id"])
        if trial.get("analysis"):
            review = page.locator(".hub-detail .model-review")
            expect(review.locator(".note")).to_be_hidden()
            review.locator("summary").click()
            expect(review.locator(".note")).to_be_visible()
        page.keyboard.press("Escape")
        page.wait_for_timeout(400)
    if nodes.count():
        page.locator(".research-hub .scale button").nth(1).click()
        page.locator(".research-hub .scale button").last.click()
        expect(page.locator(".research-hub.expanded")).to_be_visible()
        page.mouse.move(10, 10)
        save("graph")
        page.keyboard.press("Escape")
    for name in ("evidence", "visual", "design", "code", "trace"):
        go(route + "/" + name, ".desk-body.view-" + name)
        if name == "evidence":
            sample = page.locator(".assessment .sample-trigger").first
            if sample.count():
                sample.click()
                panel = page.locator(".sample-replay article:not(.loading)")
                panel.wait_for()
                assert panel.evaluate("e => e.scrollWidth <= e.clientWidth + 1")
                save("sample")
                page.keyboard.press("Escape")
                panel.wait_for(state="hidden")
            groups = page.locator(".assessment .breakdown").first
            if groups.count():
                if not groups.evaluate("e => e.open"):
                    groups.locator("summary").click()
                groups.locator("tbody tr").first.wait_for()
                save("groups")
        if ids and name == "evidence":
            page.locator(".probe-results").first.wait_for()
            expect(page.locator(".probe-results").first).to_contain_text(ids[0])
            for e in signals:
                entry = page.locator(".probe-results nav button").filter(
                    has_text=e["id"]
                )
                entry.first.click()
                expect(entry.first).to_have_attribute("aria-pressed", "true")
                expect(
                    page.locator(
                        ".probe-results .probe-signal." + e["performance"]["status"]
                    )
                ).to_be_visible()
            if signals:
                page.locator(
                    ".probe-results .probe-signal details summary"
                ).first.click()
                save("diagnosis")
                page.locator(
                    ".probe-results .probe-signal details summary"
                ).first.click()
        if name == "design" and page.locator(".process details.review").count():
            review = page.locator(".process details.review").first
            review.locator("summary").click()
            expect(review.locator(".pair").first).to_be_visible()
            review.scroll_into_view_if_needed()
            save("rehearsal")
            review.locator("summary").click()
            page.evaluate("window.scrollTo(0,0)")
        save(name)
    if "evidence" in study:
        preview_gallery(page, study, route, go, save)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", default=4396, type=int)
    parser.add_argument("--width", default=1580, type=int)
    parser.add_argument("--height", default=975, type=int)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.id):
        parser.error("Expected one local study ID")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    base = f"http://127.0.0.1:{args.port}/"
    route = "run/" + args.id
    errors = []
    cases = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(
            viewport={"width": args.width, "height": args.height},
            service_workers="block",
            reduced_motion="reduce",
        )

        def read_only(route):
            request = route.request
            if not allowed_request(base, request):
                errors.append(f"Blocked {request.method} request outside this preview")
                route.abort()
            else:
                route.continue_()

        page.route("**/*", read_only)
        page.set_default_timeout(45000)
        page.on("pageerror", lambda e: errors.append(str(e)[:100]))
        page.on(
            "response",
            lambda r: (
                errors.append(f"{r.url} {r.status}")
                if r.status >= 400 and "/api/" in r.url
                else None
            ),
        )
        study = read_study(page.request, base, args.id)
        notebook = is_notebook(study)

        def save(name):
            page.wait_for_timeout(480)
            size = page.evaluate("document.documentElement.scrollWidth-innerWidth")
            body = page.locator("body").inner_text()
            if (
                size > 1
                or len(body) < 80
                or any(
                    t in body
                    for t in (
                        "[object Object]",
                        "NaN%",
                        "undefined undefined",
                        "Internal Server Error",
                    )
                )
            ):
                errors.append(f"{name} {size} {len(body)}")
            cases.append({"page": name, "overflow": size, "characters": len(body)})
            page.screenshot(path=out / (name + ".png"))

        def go(path, selector=None):
            page.goto(base + "#" + path, wait_until="domcontentloaded")
            if selector:
                page.locator(selector).first.wait_for()
            page.evaluate("document.fonts.ready")

        go("workspace", ".shelf")
        save("workspace")
        go("new/open", ".ri")
        save("intake")
        if notebook:
            preview_notebook(page, route, go, save)
        else:
            preview_project(page, study, route, go, save)
        browser.close()
    print(
        json.dumps(
            {
                "study": args.id,
                "width": args.width,
                "height": args.height,
                "pages": cases,
                "errors": errors,
            }
        )
    )
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
