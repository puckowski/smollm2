from time import monotonic

import pytest

from smollm2_lora.browser_reward import (
    BrowserRewardFunction,
    BrowserRewardScorer,
    IsolatedBrowserRewardScorer,
    RewardBreakdown,
    _threejs_checks,
    _quality_score,
    calculate_reward,
    completion_text,
    extract_html,
    javascript_correctness_reward,
)


def test_extract_html_from_fence() -> None:
    assert extract_html("Here it is:\n```html\n<!doctype html>\n```") == "<!doctype html>"


def test_weighted_reward() -> None:
    reward = calculate_reward(
        loads=1,
        visual=1,
        behavior=1,
        requirements=1,
        compatibility=1,
        quality=1,
    )
    assert reward == 1


def test_quality_score_does_not_treat_spread_or_display_ellipsis_as_placeholder() -> None:
    html = """<!doctype html><body><div>Growing...</div><script>
    const expanded = [...items];
    requestAnimationFrame(() => {});
    addEventListener('resize', () => {});
    </script></body></html>"""

    assert _quality_score(html) == 1


def test_quality_score_rejects_explicit_ellipsis_placeholder() -> None:
    html = """<!doctype html><body><script>
    requestAnimationFrame(() => {});
    addEventListener('resize', () => {});
    </script><!-- ... --></body></html>"""

    assert _quality_score(html) == 0.75


def test_hard_reward_gates() -> None:
    components = {
        "loads": 1,
        "visual": 1,
        "behavior": 1,
        "requirements": 1,
        "compatibility": 1,
        "quality": 1,
    }
    assert calculate_reward(**components, syntax_failure=True) == 0
    assert calculate_reward(**components, runtime_exception=True) == 0.2
    assert calculate_reward(**components, blank_canvas=True) == 0.3
    assert calculate_reward(**components, missing_core_behavior=True) == 0.5


def test_completion_text_accepts_grpo_chat_completion() -> None:
    assert completion_text([{"role": "assistant", "content": "<html></html>"}]) == "<html></html>"
    assert BrowserRewardFunction().__name__ == "quality_reward"
    assert BrowserRewardFunction(kind="javascript").__name__ == "javascript_reward"


def test_javascript_reward_requires_complete_error_free_result() -> None:
    clean = RewardBreakdown(
        reward=1,
        loads=1,
        visual=1,
        behavior=1,
        requirements=1,
        compatibility=1,
        quality=1,
        complete_document=True,
        has_javascript=True,
        valid_imports=True,
        scene_created=True,
        camera_created=True,
        renderer_created=True,
    )
    assert javascript_correctness_reward(clean) == 1
    assert javascript_correctness_reward(
        RewardBreakdown(**{**clean.__dict__, "runtime_exception": True, "errors": ("boom",)})
    ) == 0.8
    assert javascript_correctness_reward(
        RewardBreakdown(**{**clean.__dict__, "complete_document": False})
    ) == 0.9
    assert javascript_correctness_reward(
        RewardBreakdown(**{**clean.__dict__, "ascii_only": False})
    ) == 0.95
    assert javascript_correctness_reward(
        RewardBreakdown(**{**clean.__dict__, "syntax_failure": True, "errors": ("syntax",)})
    ) == 0


def test_javascript_reward_is_granular_without_rewarding_empty_html() -> None:
    empty = RewardBreakdown(0, 0, 0, 0, 0, 0, 0)
    partial = RewardBreakdown(
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        has_javascript=True,
        valid_imports=True,
        scene_created=True,
    )

    assert javascript_correctness_reward(empty) == 0
    assert javascript_correctness_reward(partial) == 0.7


def browser_scorer() -> BrowserRewardScorer:
    playwright = pytest.importorskip("playwright.sync_api")
    try:
        return BrowserRewardScorer(settle_ms=10)
    except playwright.Error as error:
        pytest.skip(f"Playwright Chromium is unavailable: {error}")


def test_browser_scorer_detects_visible_canvas() -> None:
    scorer = browser_scorer()
    try:
        result = scorer.score(
            """<!doctype html><canvas></canvas><script>
            const canvas = document.querySelector('canvas');
            canvas.width = 100; canvas.height = 100;
            const context = canvas.getContext('2d');
            context.fillStyle = 'red'; context.fillRect(0, 0, 50, 100);
            context.fillStyle = 'blue'; context.fillRect(50, 0, 50, 100);
            </script>"""
        )
    finally:
        scorer.close()
    assert result.loads == 1
    assert 0 < result.visual < 1
    assert not result.blank_canvas
    assert not result.errors


def test_browser_scorer_reports_threejs_structure_checks() -> None:
    scorer = browser_scorer()
    try:
        result = scorer.score(
            """<!doctype html><html><body>
            <script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.module.js"}}</script>
            <script type="module">
            import * as THREE from 'three';
            const scene = new THREE.Scene();
            const camera = new THREE.PerspectiveCamera(60, 1, 0.1, 100);
            const renderer = new THREE.WebGLRenderer();
            document.body.appendChild(renderer.domElement);
            renderer.render(scene, camera);
            </script></body></html>"""
        )
    finally:
        scorer.close()
    assert result.valid_imports
    assert result.scene_created
    assert result.camera_created
    assert result.renderer_created
    assert result.loads == 1


def test_browser_scorer_accepts_minified_namespace_import() -> None:
    html = """<script type="importmap">
        {"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.module.js"}}
        </script><script type="module">
        import*as THREE from'three';
        new THREE.Scene();
        new THREE.PerspectiveCamera();
        new THREE.WebGLRenderer();
        </script>"""

    valid_imports, _, _, _ = _threejs_checks(html)

    assert valid_imports


def test_browser_scorer_applies_syntax_and_blank_gates() -> None:
    scorer = browser_scorer()
    try:
        blank = scorer.score("<!doctype html><canvas width='100' height='100'></canvas>")
        broken = scorer.score("<!doctype html><canvas></canvas><script>const = ;</script>")
        numeric_separator = scorer.score(
            "<!doctype html><canvas></canvas><script>const broken = 1__0;</script>"
        )
    finally:
        scorer.close()
    assert blank.blank_canvas
    assert blank.reward <= 0.3
    assert broken.syntax_failure
    assert broken.reward == 0
    assert numeric_separator.syntax_failure
    assert numeric_separator.reward == 0


def test_browser_scorer_exercises_key_handlers() -> None:
    scorer = browser_scorer()
    try:
        result = scorer.score(
            """<!doctype html><html><body><canvas></canvas><script>
            addEventListener('keydown', event => {
                if (event.code === 'KeyR') throw new Error('broken R handler');
            });
            </script></body></html>"""
        )
    finally:
        scorer.close()
    assert result.runtime_exception
    assert not result.early_runtime_exception
    assert "broken R handler" in " ".join(result.errors)
    assert javascript_correctness_reward(result) == 0.35


def test_browser_scorer_detects_first_animation_frame_error() -> None:
    scorer = browser_scorer()
    try:
        result = scorer.score(
            """<!doctype html><html><body><canvas></canvas><script>
            requestAnimationFrame(() => { throw new Error('first-frame failure'); });
            </script></body></html>"""
        )
    finally:
        scorer.close()
    assert result.early_runtime_exception
    assert "first-frame failure" in " ".join(result.errors)
    assert javascript_correctness_reward(result) == 0.35


def test_isolated_browser_scorer_stops_synchronous_infinite_loop() -> None:
    pytest.importorskip("playwright.sync_api")
    scorer = IsolatedBrowserRewardScorer(
        timeout_ms=250,
        settle_ms=10,
        hard_timeout_ms=5_000,
    )
    started = monotonic()
    try:
        result = scorer.score(
            "<!doctype html><script>setTimeout(()=>{while(true){}},0)</script>"
        )
        timeout_elapsed = monotonic() - started
        scorer.hard_timeout_ms = 15_000
        recovered = scorer.score(
            """<!doctype html><canvas></canvas><script>
            const context = document.querySelector('canvas').getContext('2d');
            context.fillStyle = 'red'; context.fillRect(0, 0, 150, 150);
            context.fillStyle = 'blue'; context.fillRect(150, 0, 150, 150);
            </script>"""
        )
    finally:
        scorer.close()

    assert timeout_elapsed < 10
    assert result.reward == 0
    assert result.runtime_exception
    assert "hard timeout" in " ".join(result.errors)
    assert recovered.loads == 1
    assert not recovered.blank_canvas