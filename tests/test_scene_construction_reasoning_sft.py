import importlib
import json
from pathlib import Path

import pytest


def load_builder(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("data").resolve()))
    return importlib.import_module("build_scene_construction_reasoning_sft")


def test_dataset_rebuilds_and_excludes_held_out_prompts(monkeypatch, tmp_path):
    builder = load_builder(monkeypatch)
    replay = Path("data/reasoning-three-v8.jsonl")
    scenes = Path("data/threejs-scenes-games-v1.jsonl")
    output = tmp_path / "scenes.jsonl"
    total, detailed = builder.build(replay, scenes, output)
    assert output.read_bytes() == Path("data/scene-construction-reasoning-sft-v1.jsonl").read_bytes()
    records = list(map(json.loads, output.read_text(encoding="utf-8").splitlines()))
    original = list(map(json.loads, replay.read_text(encoding="utf-8").splitlines()))
    assert total == len(records)
    assert detailed == len(builder.EXAMPLES) + len(builder.CURATED_PLANS)
    assert records[:len(builder.REPLAY_INDICES)] == [
        original[i - 1] for i in builder.REPLAY_INDICES
    ]
    held_out = builder.evaluation_prompts() + [
        builder.normalize(prompt) for prompt in builder.EVAL_PROMPTS
    ]
    for record in records:
        messages = record["messages"]
        prompt = messages[1]["content"]
        assert [m["role"] for m in messages] == ["system", "user", "assistant"]
        assert not builder.held_out_match(prompt, held_out)
        assert not {"solar", "planet", "planets"} & set(builder.normalize(prompt).split())
        plan, html = messages[2]["content"].split("\n\nHTML:\n", 1)
        assert plan.startswith("Plan: ")
        assert html.lower().rstrip().endswith("</html>")


def test_builder_rejects_modified_sources_and_overwrite(monkeypatch, tmp_path):
    builder = load_builder(monkeypatch)
    replay = Path("data/reasoning-three-v8.jsonl")
    scenes = Path("data/threejs-scenes-games-v1.jsonl")
    changed = tmp_path / "changed.jsonl"
    changed.write_bytes(replay.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Replay data changed"):
        builder.build(changed, scenes, tmp_path / "output.jsonl")
    output = tmp_path / "existing.jsonl"
    output.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        builder.build(replay, scenes, output)
    assert output.read_text(encoding="utf-8") == "keep"


def test_new_scenes_render_animate_and_resize(monkeypatch):
    playwright = pytest.importorskip("playwright.sync_api")
    from smollm2_lora.browser_reward import _visible_color_count

    builder = load_builder(monkeypatch)
    with playwright.sync_playwright() as driver:
        browser = driver.chromium.launch(
            headless=True, args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
        )
        try:
            targets = ["rotor", "cloud", "pivot", "drops[0]", "arm", "boat"]
            for (prompt, _, script), target in zip(builder.EXAMPLES, targets, strict=True):
                page = browser.new_page(viewport={"width": 800, "height": 600})
                errors = []
                page.on("pageerror", lambda error, errors=errors: errors.append(str(error)))
                page.on("console", lambda message, errors=errors: errors.append(message.text)
                        if message.type == "error" else None)
                page.on("requestfailed", lambda request, errors=errors: errors.append(request.url))
                html = builder.scene_html(script)
                marker = "renderer.setAnimationLoop(time=>"
                assert html.count(marker) == 1
                html = html.replace(
                    marker, f"window.probe={{scene,camera,renderer,update,target:{target}}};" + marker
                )
                page.set_content(html, wait_until="load", timeout=30000)
                page.wait_for_function("window.probe", timeout=30000)
                page.evaluate("() => probe.renderer.setAnimationLoop(null)")
                matrices = """() => {
                    probe.scene.updateMatrixWorld(true);
                    const meshes = [];
                    probe.scene.traverse(obj => { if (obj.isMesh) meshes.push(obj.matrixWorld.toArray()); });
                    return meshes;
                }"""
                page.evaluate("() => {probe.update(0);probe.renderer.render(probe.scene,probe.camera)}")
                before = page.evaluate(matrices)
                target_before = page.evaluate(
                    "() => [...probe.target.position.toArray(),...probe.target.quaternion.toArray()]"
                )
                camera_before = page.evaluate("() => probe.camera.position.toArray()")
                assert len(before) >= 10, prompt
                assert _visible_color_count(page, page.locator("canvas")) >= 3, prompt
                page.evaluate("() => {probe.update(1);probe.renderer.render(probe.scene,probe.camera)}")
                after = page.evaluate(matrices)
                assert before != after, prompt
                assert page.evaluate(
                    "() => [...probe.target.position.toArray(),...probe.target.quaternion.toArray()]"
                ) != target_before, prompt
                assert page.evaluate("() => probe.camera.position.toArray()") == camera_before
                assert all(isinstance(value, (int, float)) for mesh in after for value in mesh)
                page.set_viewport_size({"width": 650, "height": 500})
                page.wait_for_function("probe.camera.aspect === 650 / 500")
                assert page.evaluate("() => probe.renderer.domElement.width") == 650
                assert not errors, (prompt, errors)
                page.close()
        finally:
            browser.close()
