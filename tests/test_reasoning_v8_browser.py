import json
from pathlib import Path

import pytest

from smollm2_lora.browser_reward import _visible_color_count

playwright = pytest.importorskip("playwright.sync_api")


def test_v8_pointer_lock_examples():
    records = [
        json.loads(line)
        for line in Path("data/reasoning-three-v8.jsonl").read_text(encoding="utf-8").splitlines()
    ][141:]
    assert len(records) == 8
    with playwright.sync_playwright() as driver:
        browser = driver.chromium.launch(
            headless=True, args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
        )
        try:
            for index, record in enumerate(records):
                page = browser.new_page(viewport={"width": 800, "height": 600})
                errors = []
                page.on("pageerror", lambda error, errors=errors: errors.append(str(error)))
                page.on("console", lambda message, errors=errors: errors.append(message.text)
                        if message.type == "error" else None)
                page.on("requestfailed", lambda request, errors=errors: errors.append(request.url))
                html = record["messages"][2]["content"].split("\n\nHTML:\n", 1)[1]
                marker = "const clock=new THREE.Clock();"
                assert html.count(marker) == 1
                html = html.replace(
                    marker, "window.probe={controls,camera,renderer,scene,keys,step:dt=>update(dt)};" + marker
                )
                page.set_content(html, wait_until="load", timeout=30000)
                page.wait_for_function("window.probe", timeout=30000)
                page.wait_for_timeout(200)
                assert _visible_color_count(page, page.locator("canvas")) >= 2, index
                page.evaluate("() => probe.renderer.setAnimationLoop(null)")
                assert page.evaluate("() => !probe.controls.isLocked && !document.pointerLockElement")
                if index == 4:
                    assert page.evaluate("() => probe.controls.minPolarAngle") == pytest.approx(0.785398)
                    assert page.evaluate("() => probe.controls.maxPolarAngle") == pytest.approx(2.356194)
                if index == 5:
                    page.locator("#speed").evaluate(
                        "(e)=>{e.value='1.5';e.dispatchEvent(new Event('input',{bubbles:true}))}"
                    )
                    assert page.evaluate("() => probe.controls.pointerSpeed") == 1.5
                if index in (1, 2, 3):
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
                assert "Locked" in page.locator("#status").inner_text()
                if index == 0:
                    before = page.evaluate("() => probe.camera.quaternion.toArray()")
                    page.mouse.move(400, 300)
                    page.mouse.move(470, 300)
                    page.wait_for_timeout(100)
                    assert page.evaluate("() => probe.camera.quaternion.toArray()") != before
                elif index in (1, 2, 3):
                    key = "KeyD" if index == 2 else "KeyW"
                    position = page.evaluate("() => probe.camera.position.toArray()")
                    page.keyboard.down(key)
                    page.evaluate("() => probe.step(0.5)")
                    page.keyboard.up(key)
                    assert page.evaluate("() => probe.camera.position.toArray()") != position
                    if index == 3:
                        position = page.evaluate("() => probe.camera.position.toArray()")
                        page.keyboard.down("KeyD")
                        page.evaluate("() => probe.step(0.5)")
                        page.keyboard.up("KeyD")
                        assert page.evaluate("() => probe.camera.position.toArray()") != position
                elif index == 7:
                    page.keyboard.press("KeyE")
                    assert page.locator("#result").inner_text() == "Amber sphere"
                page.keyboard.down("KeyW")
                if index == 6:
                    page.keyboard.press("KeyQ")
                else:
                    page.evaluate("() => document.exitPointerLock()")
                page.wait_for_function("!probe.controls.isLocked && !document.pointerLockElement", timeout=10000)
                assert page.locator("#start").is_visible()
                assert page.locator("#status").inner_text() == "Unlocked"
                assert page.evaluate("() => probe.keys.size") == 0
                page.keyboard.up("KeyW")
                page.set_viewport_size({"width": 650, "height": 500})
                page.wait_for_timeout(100)
                assert page.evaluate("() => probe.camera.aspect") == pytest.approx(650 / 500)
                assert not errors, (index, errors)
                page.close()
        finally:
            browser.close()
