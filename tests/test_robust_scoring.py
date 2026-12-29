import json
from pathlib import Path

import pytest

from smollm2_lora import benchmark_threejs, eval_threejs
from smollm2_lora.browser_reward import BrowserRewardScorer, RewardBreakdown
from smollm2_lora.robust_scoring import (
    calculate_robust_reward,
    extract_script_code,
    is_benign_browser_error,
    robust_quality_score,
    robust_requirement_score,
    robust_sample_passes,
    robust_threejs_checks,
    score_behavior_signals,
    score_visual_metrics,
    strip_js_comments,
)


def test_strip_js_comments_removes_comments_but_preserves_urls_in_strings() -> None:
    code = """
    // keydown Raycaster shadowMap
    const url = "https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.module.js";
    /* pointerdown requestPointerLock */
    const scene = new Scene();
    """
    stripped = strip_js_comments(code)
    assert "https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.module.js" in stripped
    assert "keydown" not in stripped
    assert "requestPointerLock" not in stripped
    assert "new Scene()" in stripped


def test_robust_threejs_checks_accepts_named_imports_and_custom_renderer_name() -> None:
    html = """<!doctype html><html><body>
    <script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.module.js"}}</script>
    <script type="module">
    import { Scene, PerspectiveCamera, WebGLRenderer } from 'three';
    const scene = new Scene();
    const camera = new PerspectiveCamera(60, 1, 0.1, 100);
    const gl = new WebGLRenderer();
    gl.render(scene, camera);
    </script></body></html>"""
    script = strip_js_comments(extract_script_code(html))
    assert robust_threejs_checks(html, script) == (True, True, True, True, True)


def test_robust_requirement_score_catches_missing_features_and_html_only_keywords() -> None:
    prompt = (
        "Create a standalone Three.js top-down checkpoint racer. Arrow keys steer and accelerate "
        "a car with simple momentum; numbered-looking checkpoint gates must be crossed in order, "
        "the current checkpoint and lap time appear in a HUD. Include resize handling."
    )
    stub_html = """<!doctype html><body><div id="hud">Arrow keys steer</div><script type="module">
    const car = new THREE.Mesh();
    renderer.setAnimationLoop(() => { car.position.x += 0.01; renderer.render(scene, camera); });
    window.onresize = () => renderer.setSize(innerWidth, innerHeight);
    </script></body></html>"""
    script = strip_js_comments(extract_script_code(stub_html))
    score, matched, missed = robust_requirement_score(prompt, stub_html, script, resize_worked=True)
    assert "keyboard_controls" in missed
    assert "hud_display" in missed
    assert "resize" in matched
    assert score < 0.75


def test_robust_requirement_score_rewards_complete_implementation() -> None:
    prompt = (
        "Create a standalone interactive Three.js Minecraft-style block editor. Show a grid-snapped "
        "block platform; click a visible block face to place an adjacent block and shift-click a "
        "block to remove it. Use raycasting, animate the scene, and handle resize."
    )
    good_html = """<!doctype html><body><script type="module">
    const raycaster = new THREE.Raycaster();
    for (let x = -2; x <= 2; x++) { scene.add(new THREE.Mesh(geo, mat)); }
    addEventListener('pointerdown', e => {
        const hits = raycaster.intersectObjects(blocks);
        if (hits.length && e.shiftKey) { /* remove */ }
    });
    renderer.setAnimationLoop(() => renderer.render(scene, camera));
    window.onresize = () => renderer.setSize(innerWidth, innerHeight);
    </script></body></html>"""
    script = strip_js_comments(extract_script_code(good_html))
    score, matched, missed = robust_requirement_score(prompt, good_html, script, resize_worked=True)
    assert "shift_click" in matched
    assert "multi_object_scene" in matched
    assert missed == []
    assert score == 1.0
    assert robust_quality_score(good_html, script) == 1.0


def test_score_visual_metrics_distinguishes_blank_trivial_and_rich_scenes() -> None:
    blank_score, is_blank = score_visual_metrics({
        "significant_colors": 1,
        "foreground_fraction": 0.001,
        "edge_density": 0.0,
        "occupied_cells": 0.0,
        "viewport_coverage": 1.0,
    })
    assert is_blank and blank_score == 0.0

    trivial_score, trivial_blank = score_visual_metrics({
        "significant_colors": 3,
        "foreground_fraction": 0.03,
        "edge_density": 0.005,
        "occupied_cells": 0.125,
        "viewport_coverage": 1.0,
    })
    assert not trivial_blank
    assert trivial_score < 0.45

    rich_score, rich_blank = score_visual_metrics({
        "significant_colors": 12,
        "foreground_fraction": 0.35,
        "edge_density": 0.05,
        "occupied_cells": 0.75,
        "viewport_coverage": 1.0,
    })
    assert not rich_blank
    assert rich_score == 1.0


def test_score_behavior_signals_requires_handler_for_interactive_credit() -> None:
    prompt = "Create an animated Three.js game where WASD moves a player and handles resize."
    no_handler = "renderer.setAnimationLoop(() => renderer.render(scene, camera));"
    with_handler = no_handler + "\naddEventListener('keydown', e => {});"

    without_score = score_behavior_signals(
        prompt,
        no_handler,
        animation_active=True,
        interaction_canvas_changed=True,
        hud_changed=False,
        resize_worked=True,
    )
    with_score = score_behavior_signals(
        prompt,
        with_handler,
        animation_active=True,
        interaction_canvas_changed=True,
        hud_changed=False,
        resize_worked=True,
    )
    assert without_score == pytest.approx(0.6)
    assert with_score == 1.0


def test_benign_browser_error_filtering() -> None:
    assert is_benign_browser_error("requestfailed: https://example.com/favicon.ico")
    assert is_benign_browser_error("pageerror: SecurityError: requestPointerLock rejected")
    assert not is_benign_browser_error("pageerror: ReferenceError: car is not defined")


def test_robust_reward_gates_and_pass_criteria() -> None:
    components = {
        "loads": 1.0,
        "visual": 0.85,
        "behavior": 0.85,
        "requirements": 0.90,
        "compatibility": 1.0,
        "quality": 0.75,
    }
    assert calculate_robust_reward(**components, syntax_failure=True) == 0.0
    assert calculate_robust_reward(**components, early_runtime_exception=True, runtime_exception=True) == 0.20
    assert calculate_robust_reward(**components, runtime_exception=True) == 0.45
    assert calculate_robust_reward(**components, blank_canvas=True) == 0.25
    assert calculate_robust_reward(**components, missing_core_behavior=True) == 0.40

    # Good stylized scene with non-ASCII HUD and visual=0.85 passes in robust mode.
    good = RewardBreakdown(
        reward=calculate_robust_reward(**components),
        ascii_only=False,
        complete_document=True,
        has_javascript=True,
        valid_imports=True,
        scene_created=True,
        camera_created=True,
        renderer_created=True,
        **components,
    )
    assert robust_sample_passes(good)
    assert not eval_threejs.sample_passes(good, robust_scoring=False)
    assert eval_threejs.sample_passes(good, robust_scoring=True)

    # Frozen scene with behavior=0.0 fails in robust mode even if visual/requirements are 1.0.
    frozen = RewardBreakdown(
        reward=0.75,
        loads=1.0,
        visual=1.0,
        behavior=0.0,
        requirements=1.0,
        compatibility=1.0,
        quality=1.0,
        complete_document=True,
        has_javascript=True,
        valid_imports=True,
        scene_created=True,
        camera_created=True,
        renderer_created=True,
    )
    assert not robust_sample_passes(frozen)


def _browser_scorer(*, robust_scoring: bool) -> BrowserRewardScorer:
    playwright = pytest.importorskip("playwright.sync_api")
    try:
        return BrowserRewardScorer(settle_ms=150, robust_scoring=robust_scoring)
    except playwright.Error as error:
        pytest.skip(f"Playwright Chromium is unavailable: {error}")


def test_robust_browser_scorer_measures_animation_interaction_and_resize() -> None:
    scorer = _browser_scorer(robust_scoring=True)
    try:
        result = scorer.score(
            """<!doctype html><html><body style="margin:0;overflow:hidden">
            <div id="hud">Score: 0</div>
            <button id="btn">Toggle</button>
            <canvas id="c"></canvas>
            <script>
            const c = document.getElementById('c');
            const ctx = c.getContext('2d');
            function resize() { c.width = innerWidth; c.height = innerHeight; }
            window.onresize = resize;
            resize();
            let t = 0, score = 0;
            addEventListener('keydown', () => { score++; document.getElementById('hud').textContent = 'Score: ' + score; });
            document.getElementById('btn').addEventListener('click', () => { score++; });
            function draw() {
                t += 0.1;
                ctx.fillStyle = '#101828';
                ctx.fillRect(0, 0, c.width, c.height);
                const colors = ['#ef4444','#f59e0b','#10b981','#3b82f6','#8b5cf6','#ec4899','#14b8a6','#eab308','#f97316','#06b6d4','#84cc16','#e11d48'];
                for (let i = 0; i < colors.length; i++) {
                    ctx.fillStyle = colors[i];
                    const x = ((i % 4) * 0.22 + 0.08) * c.width + Math.sin(t + i) * 35;
                    const y = (Math.floor(i / 4) * 0.28 + 0.1) * c.height + Math.cos(t + i) * 20;
                    ctx.fillRect(x, y, c.width * 0.14, c.height * 0.18);
                }
                requestAnimationFrame(draw);
            }
            draw();
            </script></body></html>""",
            prompt="Create an animated interactive canvas with keyboard score HUD, button, and responsive resize.",
        )
    finally:
        scorer.close()

    assert result.loads == 1.0
    assert not result.blank_canvas
    assert result.visual >= 0.85
    assert result.details is not None
    assert result.details["scoring_mode"] == "robust"
    assert result.details["animation_active"] is True
    assert result.details["hud_changed"] is True
    assert result.details["resize_worked"] is True
    assert result.behavior == 1.0


def test_robust_scoring_cli_forwarded_and_recorded(tmp_path: Path, monkeypatch) -> None:
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    suite = tmp_path / "suite.json"
    suite.write_text(
        json.dumps({"tasks": [{"id": "a", "category": "scene", "prompt": "A"}]}),
        encoding="utf-8",
    )
    output = tmp_path / "output"
    monkeypatch.setattr(
        "sys.argv",
        [
            "benchmark",
            "--adapter",
            str(adapter),
            "--suite",
            str(suite),
            "--output-dir",
            str(output),
            "--robust-scoring",
        ],
    )
    commands: list[list[str]] = []

    def fake_run(command: list[str], *, check: bool) -> None:
        commands.append(command)
        dest = Path(command[command.index("--output-dir") + 1])
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "report.json").write_text(
            json.dumps(
                {
                    "summary": {
                        "pass_rate": 1.0,
                        "syntax_error_rate": 0.0,
                        "runtime_error_rate": 0.0,
                        "mean_browser_reward": 0.9,
                        "mean_javascript_reward": 1.0,
                    },
                    "samples": [{"reward": 0.9, "passed": True, "javascript_reward": 1.0}],
                }
            ),
            encoding="utf-8",
        )

    monkeypatch.setattr(benchmark_threejs.subprocess, "run", fake_run)
    benchmark_threejs.main()

    assert len(commands) == 2
    for command in commands:
        assert "--robust-scoring" in command
        monkeypatch.setattr("sys.argv", ["eval", *command[3:]])
        assert eval_threejs.parse_args().robust_scoring is True
    comparison = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
    assert comparison["generation"]["robust_scoring"] is True
