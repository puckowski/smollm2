import base64
import json
from pathlib import Path

import pytest

from smollm2_lora.browser_reward import _visible_color_count

playwright = pytest.importorskip("playwright.sync_api")


def image_difference(page, before: bytes, after: bytes) -> int:
    images = [base64.b64encode(image).decode("ascii") for image in (before, after)]
    return page.evaluate(
        """async images => {
            async function pixels(encoded) {
                const image = new Image();
                image.src = `data:image/png;base64,${encoded}`;
                await image.decode();
                const canvas = document.createElement('canvas');
                canvas.width = image.width; canvas.height = image.height;
                const context = canvas.getContext('2d');
                context.drawImage(image, 0, 0);
                return context.getImageData(0, 0, canvas.width, canvas.height).data;
            }
            const a = await pixels(images[0]), b = await pixels(images[1]);
            let difference = 0;
            for (let i = 0; i < a.length; i += 4) {
                difference += Math.abs(a[i]-b[i]) + Math.abs(a[i+1]-b[i+1])
                    + Math.abs(a[i+2]-b[i+2]);
            }
            return difference;
        }""",
        images,
    )


def test_v7_lighting_and_interactions():
    records = [
        json.loads(line)
        for line in Path("data/reasoning-three-v7.jsonl").read_text(encoding="utf-8").splitlines()
    ][129:]
    assert len(records) == 12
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
                    marker, "window.probe={scene,camera,renderer,THREE,step:dt=>update(dt)};" + marker
                )
                page.set_content(html, wait_until="load", timeout=30000)
                page.wait_for_function("window.probe", timeout=30000)
                page.wait_for_timeout(200)
                canvas = page.locator("canvas")
                assert _visible_color_count(page, canvas) >= 2, index
                page.evaluate("() => {probe.renderer.setAnimationLoop(null);"
                              "probe.renderer.render(probe.scene,probe.camera)}")
                original = canvas.screenshot()
                light_count = page.evaluate(
                    "() => {window.lights=[];probe.scene.traverse(x=>{if(x.isLight)lights.push(x)});"
                    "lights.forEach(x=>x.visible=false);probe.renderer.render(probe.scene,probe.camera);"
                    "return lights.length}"
                )
                without_light = canvas.screenshot()
                difference = image_difference(page, original, without_light)
                if index < 10:
                    assert light_count >= 1, index
                    assert difference > 5000, (index, difference)
                else:
                    assert light_count == 0, index
                    page.evaluate("() => {probe.scene.add(new probe.THREE.AmbientLight(0xffffff,3));"
                                  "probe.renderer.render(probe.scene,probe.camera)}")
                    with_light = canvas.screenshot()
                    assert image_difference(page, original, with_light) == 0, index
                page.evaluate("() => {lights.forEach(x=>x.visible=true);"
                              "probe.renderer.render(probe.scene,probe.camera)}")
                if index in (0, 1, 3, 5, 7, 11):
                    target = "x=>x.isGroup" if index == 7 else "x=>x.isMesh"
                    axis = "z" if index in (1, 7) else "y"
                    value = f"probe.scene.children.find({target}).rotation.{axis}"
                    before = page.evaluate(f"() => {value}")
                    page.evaluate("() => probe.step(1)")
                    assert page.evaluate(f"() => {value}") != before
                elif index == 2:
                    page.click("#action")
                    assert page.evaluate("() => probe.scene.children.find(x=>x.isMesh).material.color.getHex()") == 0xff9955
                elif index == 4:
                    before = page.evaluate("() => probe.scene.children.find(x=>x.isMesh).position.x")
                    page.keyboard.down("ArrowRight")
                    page.evaluate("() => probe.step(0.5)")
                    page.keyboard.up("ArrowRight")
                    assert page.evaluate("() => probe.scene.children.find(x=>x.isMesh).position.x") > before
                    page.evaluate("() => probe.step(0.5)")
                    assert page.evaluate("() => probe.scene.children.find(x=>x.isMesh).position.x") == before + 1
                elif index == 6:
                    page.locator("#level").evaluate(
                        "(e)=>{e.value='0.5';e.dispatchEvent(new Event('input',{bubbles:true}))}"
                    )
                    assert page.evaluate("() => lights[0].intensity") == 0.5
                elif index == 8:
                    page.click("#action")
                    assert page.evaluate("() => lights.find(x=>x.isPointLight).visible") is False
                elif index == 9:
                    page.mouse.click(400, 300)
                    assert page.locator("#status").inner_text() == "Selected"
                page.set_viewport_size({"width": 650, "height": 500})
                page.wait_for_timeout(100)
                assert page.evaluate("() => probe.camera.aspect") == pytest.approx(650 / 500)
                assert not errors, (index, errors)
                page.close()
        finally:
            browser.close()
