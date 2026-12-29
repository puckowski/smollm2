import importlib
import json
from pathlib import Path

import pytest

from smollm2_lora.browser_reward import _visible_color_count


@pytest.fixture
def builder(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("data").resolve()))
    return importlib.import_module("build_pointer_lock_coding_sft")


def test_mixed_dataset_reproducible_and_disjoint(builder, tmp_path):
    source = Path("data/threejs-base-sft-v1.jsonl")
    output = tmp_path / "mixed.jsonl"
    replay, targets, skipped = builder.build(source, output)
    assert targets == 12
    assert replay > targets
    assert skipped > 0
    assert output.read_bytes() == Path("data/pointer-lock-coding-sft-v1.jsonl").read_bytes()
    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    held_out = builder.evaluation_prompts() + [
        builder.normalize(prompt) for prompt in builder.EVAL_PROMPTS
    ]
    assert len(records) == replay + targets
    assert len({builder.normalize(r["messages"][1]["content"]) for r in records}) == len(records)
    assert all(not builder.held_out_match(r["messages"][1]["content"], held_out) for r in records)
    for record in builder.targeted_examples():
        assert record in records
        assert record["messages"][2]["content"].startswith("<!doctype html>")
        assert "Plan:" not in record["messages"][2]["content"]
    with pytest.raises(FileExistsError):
        builder.build(source, output)


def test_pointer_lock_targets_in_browser(builder):
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as driver:
        browser = driver.chromium.launch(
            headless=True, args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
        )
        try:
            for index, record in enumerate(builder.targeted_examples()):
                page = browser.new_page(viewport={"width": 800, "height": 600})
                errors = []
                page.on("pageerror", lambda error, errors=errors: errors.append(str(error)))
                page.on("console", lambda message, errors=errors: errors.append(message.text)
                        if message.type == "error" else None)
                page.on("requestfailed", lambda request, errors=errors: errors.append(request.url))
                html = record["messages"][2]["content"]
                marker = "const clock=new THREE.Clock();"
                assert html.count(marker) == 1
                html = html.replace(
                    marker, "window.probe={controls,camera,renderer,keys,step:dt=>update(dt)};"
                    + marker,
                )
                page.set_content(html, wait_until="load", timeout=30000)
                page.wait_for_function("window.probe", timeout=30000)
                page.wait_for_timeout(100)
                page.evaluate("() => probe.renderer.setAnimationLoop(null)")
                assert page.locator("canvas").is_visible()
                assert _visible_color_count(page, page.locator("canvas")) >= 2, index
                assert page.evaluate("() => !probe.controls.isLocked && !document.pointerLockElement")
                if index in (3, 8, 9, 10, 11):
                    page.keyboard.down("KeyW")
                    position = page.evaluate("() => probe.camera.position.toArray()")
                    page.evaluate("() => probe.step(0.5)")
                    assert page.evaluate("() => probe.camera.position.toArray()") == position
                    page.keyboard.up("KeyW")
                page.click("#start")
                page.wait_for_function(
                    "probe.controls.isLocked && document.pointerLockElement===probe.renderer.domElement",
                    timeout=10000,
                )
                assert page.locator("#start").is_hidden()
                before = page.evaluate("() => probe.camera.quaternion.toArray()")
                page.mouse.move(400, 300)
                page.mouse.move(470, 300)
                page.wait_for_timeout(50)
                assert page.evaluate("() => probe.camera.quaternion.toArray()") != before, index
                if index in (1, 2, 3, 8, 9, 10, 11):
                    key = "KeyD" if index == 2 else "KeyW"
                    position = page.evaluate("() => probe.camera.position.toArray()")
                    page.keyboard.down(key)
                    page.evaluate("() => probe.step(0.5)")
                    page.keyboard.up(key)
                    assert page.evaluate("() => probe.camera.position.toArray()") != position, index
                if index in (3, 8, 9, 10, 11):
                    for key in ("KeyA", "KeyS", "KeyD"):
                        if index == 9:
                            page.evaluate("() => probe.camera.position.set(0,1.6,0)")
                        position = page.evaluate("() => probe.camera.position.toArray()")
                        page.keyboard.down(key)
                        page.evaluate("() => probe.step(0.1)")
                        page.keyboard.up(key)
                        assert page.evaluate("() => probe.camera.position.toArray()") != position, (index, key)
                if index == 8:
                    page.evaluate("() => probe.camera.position.set(0,1.6,0)")
                    page.keyboard.down("KeyW")
                    page.keyboard.down("Shift")
                    page.evaluate("() => probe.step(0.5)")
                    assert page.evaluate("() => probe.camera.position.length()") > 2
                    page.keyboard.up("Shift")
                    page.keyboard.up("KeyW")
                elif index == 9:
                    page.evaluate("() => {probe.camera.position.set(10,1.6,10); probe.step(0.5)}")
                    assert page.evaluate("() => Math.abs(probe.camera.position.x) <= 4 && Math.abs(probe.camera.position.z) <= 4")
                elif index == 10:
                    page.keyboard.down("KeyC")
                    page.evaluate("() => probe.step(0.5)")
                    assert page.evaluate("() => probe.camera.position.y") == 1
                    page.keyboard.up("KeyC")
                    page.evaluate("() => probe.step(0.5)")
                    assert page.evaluate("() => probe.camera.position.y") == pytest.approx(1.6)
                elif index == 11:
                    assert page.locator("#position").inner_text() != "Position: 0.0, 6.0"
                page.keyboard.down("KeyW")
                if index == 6:
                    page.keyboard.press("KeyQ")
                else:
                    page.evaluate("() => document.exitPointerLock()")
                page.wait_for_function(
                    "!probe.controls.isLocked && !document.pointerLockElement", timeout=10000
                )
                assert page.locator("#start").is_visible()
                assert page.evaluate("() => probe.keys.size") == 0
                page.keyboard.up("KeyW")
                page.set_viewport_size({"width": 650, "height": 500})
                page.wait_for_timeout(50)
                assert page.evaluate("() => probe.camera.aspect") == pytest.approx(650 / 500)
                assert not errors, (index, errors)
                page.close()
        finally:
            browser.close()
