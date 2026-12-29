import base64
import json
from pathlib import Path

import pytest

playwright = pytest.importorskip("playwright.sync_api")


@pytest.mark.parametrize(
    ("prompt", "scene", "renderer", "lit"),
    [
        ("Create a standalone Three.js index.html demonstrating clicking.", "s", "r", True),
        ("Create a standalone Three.js index.html combining transparency depth.", "s", "r", True),
        ("Create a standalone Three.js index.html combining terrain instances.", "s", "r", True),
        ("Create a standalone Three.js index.html combining maze fog.", "s", "r", True),
        (
            (
                "Create a standalone Three.js index.html demonstrating a raycast block editor "
                "that adds a neighboring cube on click. Include responsive resize handling, "
                "an animation loop, pointer interaction."
            ),
            "scene",
            "renderer",
            True,
        ),
        (
            "Show a slowly spinning ceramic teapot substitute made from a sphere in Three.js.",
            "scene",
            "renderer",
            True,
        ),
        ("Show a flat colored square in Three.js without scene lighting.", "scene", "renderer", False),
    ],
)
def test_training_examples_render_with_correct_lighting(prompt, scene, renderer, lit):
    records = [
        json.loads(line)
        for line in Path("data/train-three.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    matches = [
        record
        for record in records
        if record["messages"][1]["content"] == prompt
        and f"const {scene}=new THREE.Scene()" in record["messages"][-1]["content"]
    ]
    assert len(matches) == 1
    html = matches[0]["messages"][-1]["content"]
    marker = f"{renderer}.setAnimationLoop("
    assert html.count(marker) == 1
    camera = "camera" if scene == "scene" else "c"
    html = html.replace(
        marker, f"window.probe={{scene:{scene},renderer:{renderer},camera:{camera},THREE}};" + marker, 1
    )
    with playwright.sync_playwright() as driver:
        browser = driver.chromium.launch(
            headless=True, args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
        )
        try:
            page = browser.new_page(viewport={"width": 800, "height": 600})
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("requestfailed", lambda request: errors.append(request.url))
            page.set_content(html, wait_until="load", timeout=30000)
            page.wait_for_function("window.probe", timeout=30000)
            page.evaluate(
                "() => {probe.renderer.setAnimationLoop(null);"
                "probe.renderer.render(probe.scene,probe.camera)}"
            )
            before = page.locator("canvas").screenshot()
            light_count = page.evaluate(
                "() => {let count=0;probe.scene.traverse(x=>{if(x.isLight){count++;x.visible=false}});"
                "if(!count)probe.scene.add(new probe.THREE.AmbientLight(0xffffff,3));"
                "probe.renderer.render(probe.scene,probe.camera);return count}"
            )
            after = page.locator("canvas").screenshot()
            difference = page.evaluate(
                """async images => {
                    async function pixels(encoded) {
                        const image = new Image();
                        image.src = `data:image/png;base64,${encoded}`;
                        await image.decode();
                        const canvas = document.createElement('canvas');
                        canvas.width = image.width; canvas.height = image.height;
                        const ctx = canvas.getContext('2d');
                        ctx.drawImage(image, 0, 0);
                        return ctx.getImageData(0, 0, canvas.width, canvas.height).data;
                    }
                    const a = await pixels(images[0]), b = await pixels(images[1]);
                    let difference = 0;
                    for (let i = 0; i < a.length; i += 4)
                        difference += Math.abs(a[i]-b[i]) + Math.abs(a[i+1]-b[i+1])
                            + Math.abs(a[i+2]-b[i+2]);
                    return difference;
                }""",
                [base64.b64encode(image).decode("ascii") for image in (before, after)],
            )
            if lit:
                assert light_count > 0
                assert difference > 5000
            else:
                assert light_count == 0
                assert difference == 0
            assert not errors
        finally:
            browser.close()
