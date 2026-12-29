import argparse
import atexit
import base64
import json
import multiprocessing
import queue
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from smollm2_lora.robust_scoring import (
    IMPORT_FAILURE_PATTERN,
    SYNTAX_ERROR_PATTERN,
    add_robust_scoring_argument,
    analyze_canvas_visual,
    calculate_robust_reward,
    canvas_diff_fraction,
    extract_script_code,
    is_benign_browser_error,
    robust_compatibility_score,
    robust_quality_score,
    robust_requirement_score,
    robust_threejs_checks,
    score_behavior_signals,
    score_visual_metrics,
    strip_js_comments,
)

WEIGHTS = {
    "loads": 0.25,
    "visual": 0.20,
    "behavior": 0.25,
    "requirements": 0.15,
    "compatibility": 0.10,
    "quality": 0.05,
}


@dataclass(frozen=True)
class RewardBreakdown:
    reward: float
    loads: float
    visual: float
    behavior: float
    requirements: float
    compatibility: float
    quality: float
    syntax_failure: bool = False
    runtime_exception: bool = False
    early_runtime_exception: bool = False
    blank_canvas: bool = False
    missing_core_behavior: bool = False
    complete_document: bool = False
    ascii_only: bool = True
    has_javascript: bool = False
    valid_imports: bool = False
    scene_created: bool = False
    camera_created: bool = False
    renderer_created: bool = False
    errors: tuple[str, ...] = ()
    details: dict[str, Any] | None = None


def extract_html(completion: str) -> str:
    fenced = re.search(r"```(?:html)?\s*(.*?)```", completion, re.IGNORECASE | re.DOTALL)
    return fenced.group(1).strip() if fenced else completion.strip()


def _contains_any(text: str, patterns: tuple[str, ...]) -> bool:
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)


def _requirement_score(prompt: str, html: str) -> float:
    checks: list[bool] = []
    requested_features = {
        r"\b(resize|responsive)\b": (r"resize", r"setSize\s*\("),
        r"\b(mouse|pointer|click|drag|hover)\b": (r"pointer", r"mouse", r"click", r"Raycaster"),
        r"\b(keyboard|wasd|arrow keys?)\b": (r"keydown", r"keyup", r"KeyboardEvent"),
        r"\b(touch|mobile)\b": (r"touch", r"pointer"),
        r"\b(shadow|shadows)\b": (r"shadowMap", r"castShadow", r"receiveShadow"),
        r"\b(animate|animation|game|movement|moving|rotate)\b": (
            r"setAnimationLoop",
            r"requestAnimationFrame",
        ),
        r"\b(score|health|hud|interface)\b": (r"getElementById", r"querySelector", r"innerText", r"textContent"),
    }
    for prompt_pattern, code_patterns in requested_features.items():
        if re.search(prompt_pattern, prompt, re.IGNORECASE):
            checks.append(_contains_any(html, code_patterns))
    return sum(checks) / len(checks) if checks else 1.0


def _compatibility_score(html: str) -> float:
    checks = [
        bool(re.search(r"(?:from\s*['\"]three['\"]|three\.module\.js)", html)),
        not _contains_any(html, (r"THREE\.Geometry\b", r"examples/js/", r"\.addAttribute\s*\(")),
        not bool(re.search(r"https?://[^\"']*(?:latest|three\.js/(?:build|examples))", html)),
    ]
    return sum(checks) / len(checks)


def _quality_score(html: str) -> float:
    checks = [
        bool(re.search(r"<!doctype\s+html", html, re.IGNORECASE)),
        _contains_any(html, (r"setAnimationLoop", r"requestAnimationFrame")),
        bool(re.search(r"addEventListener\s*\(\s*['\"]resize", html)),
        not _contains_any(
            html,
            (
                r"\bTODO\b",
                r"your[-_ ]?code[-_ ]?here",
                r"<!--\s*\.\.\.\s*-->",
                r"/\*\s*\.\.\.\s*\*/",
                r"(?m)//[ \t]*\.\.\.[ \t]*$",
                r">\s*\.\.\.\s*<",
            ),
        ),
    ]
    return sum(checks) / len(checks)


def calculate_reward(
    *,
    loads: float,
    visual: float,
    behavior: float,
    requirements: float,
    compatibility: float,
    quality: float,
    syntax_failure: bool = False,
    runtime_exception: bool = False,
    blank_canvas: bool = False,
    missing_core_behavior: bool = False,
) -> float:
    if syntax_failure:
        return 0.0
    reward = sum(
        WEIGHTS[name] * value
        for name, value in {
            "loads": loads,
            "visual": visual,
            "behavior": behavior,
            "requirements": requirements,
            "compatibility": compatibility,
            "quality": quality,
        }.items()
    )
    if runtime_exception:
        reward = min(reward, 0.2)
    if blank_canvas:
        reward = min(reward, 0.3)
    if missing_core_behavior:
        reward = min(reward, 0.5)
    return round(reward, 6)


def javascript_correctness_reward(result: RewardBreakdown) -> float:
    if result.syntax_failure:
        return 0.0
    syntax_valid = result.has_javascript and not result.syntax_failure
    runtime_clean = syntax_valid and not result.runtime_exception and not result.errors
    checks = (
        (0.10, result.complete_document),
        (0.05, result.has_javascript and result.ascii_only),
        (0.15, result.valid_imports),
        (0.20, syntax_valid),
        (0.20, runtime_clean),
        (0.10, result.scene_created),
        (0.10, result.camera_created),
        (0.10, result.renderer_created and result.loads == 1),
    )
    return round(sum(weight for weight, passed in checks if passed), 6)


def _threejs_checks(html: str) -> tuple[bool, bool, bool, bool]:
    module_import = bool(
        re.search(
            r"import\s*(?:\*\s*as\s+THREE|\{[^}]+\})\s+from\s*['\"](?:three|https?://[^'\"]*three[^'\"]*)['\"]",
            html,
            re.IGNORECASE,
        )
    )
    import_map = bool(
        re.search(r"<script[^>]+type=['\"]importmap['\"][^>]*>.*?['\"]three['\"]\s*:", html, re.IGNORECASE | re.DOTALL)
    )
    global_import = bool(
        re.search(r"<script[^>]+src=['\"]https?://[^'\"]*three(?:\.min)?\.js[^'\"]*['\"]", html, re.IGNORECASE)
    )
    direct_module_import = bool(
        re.search(r"from\s*['\"]https?://[^'\"]*three[^'\"]*['\"]", html, re.IGNORECASE)
    )
    valid_imports = global_import or (module_import and (import_map or direct_module_import))
    scene_created = bool(re.search(r"new\s+THREE\.Scene\s*\(", html))
    camera_created = bool(
        re.search(r"new\s+THREE\.(?:Perspective|Orthographic)Camera\s*\(", html)
    )
    renderer_created = bool(re.search(r"new\s+THREE\.WebGLRenderer\s*\(", html))
    return valid_imports, scene_created, camera_created, renderer_created


def _visible_color_count(page, canvas) -> int:
    screenshot = base64.b64encode(canvas.screenshot()).decode("ascii")
    return page.evaluate(
        """async screenshot => {
            const image = new Image();
            image.src = `data:image/png;base64,${screenshot}`;
            await image.decode();
            const sample = document.createElement('canvas');
            sample.width = 64;
            sample.height = 64;
            const context = sample.getContext('2d');
            context.drawImage(image, 0, 0, sample.width, sample.height);
            const data = context.getImageData(0, 0, sample.width, sample.height).data;
            const colors = new Set();
            for (let i = 0; i < data.length; i += 16) {
                colors.add(`${data[i]},${data[i + 1]},${data[i + 2]},${data[i + 3]}`);
            }
            return colors.size;
        }""",
        screenshot,
    )


class BrowserRewardScorer:
    def __init__(
        self,
        *,
        timeout_ms: int = 15_000,
        settle_ms: int = 1_000,
        robust_scoring: bool = False,
    ) -> None:
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as error:
            raise RuntimeError(
                "Browser RLVR requires Playwright. Install it with "
                "`python -m pip install -e \".[rlvr]\"` and then run "
                "`python -m playwright install chromium`."
            ) from error

        self.timeout_ms = timeout_ms
        self.settle_ms = settle_ms
        self.robust_scoring = robust_scoring
        self._playwright = sync_playwright().start()
        self._browser = self._playwright.chromium.launch(headless=True)
        atexit.register(self.close)

    def close(self) -> None:
        if getattr(self, "_browser", None) is not None:
            self._browser.close()
            self._browser = None
        if getattr(self, "_playwright", None) is not None:
            self._playwright.stop()
            self._playwright = None

    def score(self, completion: str, prompt: str = "") -> RewardBreakdown:
        if self.robust_scoring:
            return self._score_robust(completion, prompt)
        from playwright.sync_api import Error as PlaywrightError

        html = extract_html(completion)
        ascii_only = html.isascii()
        has_javascript = bool(re.search(r"<script\b[^>]*>.*?</script\s*>", html, re.IGNORECASE | re.DOTALL))
        complete_document = all(
            re.search(pattern, html, re.IGNORECASE)
            for pattern in (r"<!doctype\s+html", r"</script\s*>", r"</body\s*>", r"</html\s*>")
        )
        valid_imports, scene_created, camera_created, renderer_created = _threejs_checks(html)
        missing_core = not (
            scene_created
            and camera_created
            and renderer_created
            and re.search(r"(?:renderer|render)\.render\s*\(|setAnimationLoop\s*\(", html)
        )
        requirements = _requirement_score(prompt, html)
        compatibility = _compatibility_score(html)
        quality = _quality_score(html)
        errors: list[str] = []
        syntax_failure = False
        runtime_exception = False
        early_runtime_exception = False
        blank_canvas = True
        loads = 0.0
        visual = 0.0
        behavior = 0.0

        page = self._browser.new_page(viewport={"width": 800, "height": 600})
        page.set_default_timeout(self.timeout_ms)
        page.on(
            "console",
            lambda message: errors.append(f"console: {message.text}")
            if message.type == "error"
            else None,
        )
        page.on("pageerror", lambda error: errors.append(f"pageerror: {error}"))
        page.on("requestfailed", lambda request: errors.append(f"requestfailed: {request.url}"))
        try:
            page.set_content(html, wait_until="load", timeout=self.timeout_ms)
            # Give module scripts and Three.js animation loops two frames to surface early errors.
            page.evaluate(
                """() => new Promise(resolve => requestAnimationFrame(
                    () => requestAnimationFrame(resolve)
                ))"""
            )
            early_runtime_exception = bool(errors)
            page.wait_for_timeout(self.settle_ms)
            canvas_count = page.locator("canvas").count()
            loads = float(canvas_count > 0)
            if canvas_count:
                canvas = page.locator("canvas").first
                visible_colors = _visible_color_count(page, canvas)
                blank_canvas = visible_colors < 2
                visual = min(1.0, max(0.0, (visible_colors - 1) / 15))
                before = page.screenshot()
                bounds = canvas.bounding_box()
                if bounds:
                    for x_fraction, y_fraction in ((0.25, 0.25), (0.5, 0.5), (0.75, 0.75)):
                        page.mouse.click(
                            bounds["x"] + bounds["width"] * x_fraction,
                            bounds["y"] + bounds["height"] * y_fraction,
                        )
                for key in ("KeyW", "ArrowUp", "Space"):
                    page.keyboard.down(key)
                    page.wait_for_timeout(100)
                    page.keyboard.up(key)
                for key in ("KeyR", "KeyE", "Enter"):
                    page.keyboard.press(key)
                if bounds:
                    page.keyboard.down("Shift")
                    page.mouse.click(
                        bounds["x"] + bounds["width"] * 0.5,
                        bounds["y"] + bounds["height"] * 0.5,
                    )
                    page.keyboard.up("Shift")
                page.wait_for_timeout(min(self.settle_ms, 500))
                after = page.screenshot()
                behavior = float(before != after)
        except PlaywrightError as error:
            errors.append(f"browser: {error}")
        finally:
            page.close()

        syntax_failure = any(
            re.search(
                r"SyntaxError|Failed to execute 'write' on 'Document'|Unexpected token|"
                r"Unexpected identifier|Invalid or unexpected token|"
                r"missing \) after argument list|numeric separator",
                error,
                re.IGNORECASE,
            )
            for error in errors
        )
        runtime_exception = bool(errors) and not syntax_failure
        import_failure = any(
            re.search(
                r"Failed to resolve module specifier|Failed to fetch dynamically imported module|"
                r"requestfailed: .*three(?:\.module|\.min)?\.js",
                error,
                re.IGNORECASE,
            )
            for error in errors
        )
        valid_imports = valid_imports and not import_failure
        reward = calculate_reward(
            loads=loads,
            visual=visual,
            behavior=behavior,
            requirements=requirements,
            compatibility=compatibility,
            quality=quality,
            syntax_failure=syntax_failure,
            runtime_exception=runtime_exception,
            blank_canvas=blank_canvas,
            missing_core_behavior=missing_core or requirements == 0,
        )
        return RewardBreakdown(
            reward=reward,
            loads=loads,
            visual=visual,
            behavior=behavior,
            requirements=requirements,
            compatibility=compatibility,
            quality=quality,
            syntax_failure=syntax_failure,
            runtime_exception=runtime_exception,
            early_runtime_exception=early_runtime_exception,
            blank_canvas=blank_canvas,
            missing_core_behavior=missing_core or requirements == 0,
            complete_document=complete_document,
            ascii_only=ascii_only,
            has_javascript=has_javascript,
            valid_imports=valid_imports,
            scene_created=scene_created,
            camera_created=camera_created,
            renderer_created=renderer_created,
            errors=tuple(errors),
        )

    def _score_robust(self, completion: str, prompt: str = "") -> RewardBreakdown:
        from playwright.sync_api import Error as PlaywrightError

        html = extract_html(completion)
        ascii_only = html.isascii()
        raw_script = extract_script_code(html)
        script_code = strip_js_comments(raw_script)
        has_javascript = bool(raw_script.strip())
        complete_document = all(
            re.search(pattern, html, re.IGNORECASE)
            for pattern in (r"<!doctype\s+html", r"</script\s*>", r"</body\s*>", r"</html\s*>")
        )
        valid_imports, scene_created, camera_created, renderer_created, render_called = (
            robust_threejs_checks(html, script_code)
        )
        missing_core = not (
            scene_created and camera_created and renderer_created and render_called
        )
        compatibility = robust_compatibility_score(html, script_code)
        quality = robust_quality_score(html, script_code)

        raw_errors: list[str] = []
        early_raw_errors = 0
        blank_canvas = True
        loads = 0.0
        visual = 0.0
        behavior = 0.0
        visual_metrics: dict[str, float] = {}
        animation_active = False
        interaction_canvas_changed = False
        hud_changed = False
        resize_worked = False

        viewport = {"width": 800, "height": 600}
        page = self._browser.new_page(viewport=viewport)
        page.set_default_timeout(self.timeout_ms)
        page.on(
            "console",
            lambda message: raw_errors.append(f"console: {message.text}")
            if message.type == "error"
            else None,
        )
        page.on("pageerror", lambda error: raw_errors.append(f"pageerror: {error}"))
        page.on("requestfailed", lambda request: raw_errors.append(f"requestfailed: {request.url}"))
        try:
            page.set_content(html, wait_until="load", timeout=self.timeout_ms)
            page.evaluate(
                """() => new Promise(resolve => requestAnimationFrame(
                    () => requestAnimationFrame(resolve)
                ))"""
            )
            early_raw_errors = len([err for err in raw_errors if not is_benign_browser_error(err)])
            page.wait_for_timeout(self.settle_ms)
            canvas_count = page.locator("canvas").count()
            loads = float(canvas_count > 0)
            if canvas_count:
                canvas = page.locator("canvas").first
                visual_metrics, canvas_t0 = analyze_canvas_visual(page, canvas, viewport)
                visual, blank_canvas = score_visual_metrics(visual_metrics)

                # Phase A: passive animation check on the canvas itself.
                page.wait_for_timeout(max(120, min(self.settle_ms, 350)))
                canvas_t1 = base64.b64encode(canvas.screenshot()).decode("ascii")
                animation_diff = canvas_diff_fraction(page, canvas_t0, canvas_t1)
                animation_active = animation_diff > 0.001

                # Phase B: interactive input check (pointer, keyboard, and UI controls).
                hud_before = page.evaluate("() => (document.body.innerText || '').trim()")
                bounds = canvas.bounding_box()
                if bounds:
                    for x_frac, y_frac in (
                        (0.25, 0.5),
                        (0.5, 0.5),
                        (0.75, 0.5),
                        (0.5, 0.35),
                        (0.5, 0.65),
                    ):
                        page.mouse.move(
                            bounds["x"] + bounds["width"] * x_frac,
                            bounds["y"] + bounds["height"] * y_frac,
                        )
                    for x_frac, y_frac in ((0.5, 0.5), (0.35, 0.5), (0.65, 0.5)):
                        page.mouse.click(
                            bounds["x"] + bounds["width"] * x_frac,
                            bounds["y"] + bounds["height"] * y_frac,
                        )
                for key in ("KeyW", "ArrowUp", "KeyD", "Space"):
                    page.keyboard.down(key)
                    page.wait_for_timeout(80)
                    page.keyboard.up(key)
                for key in ("Digit1", "Digit2", "KeyR", "Enter"):
                    page.keyboard.press(key)
                if bounds:
                    page.keyboard.down("Shift")
                    page.mouse.click(
                        bounds["x"] + bounds["width"] * 0.5,
                        bounds["y"] + bounds["height"] * 0.5,
                    )
                    page.keyboard.up("Shift")
                buttons = page.locator("button:visible")
                for button_idx in range(min(buttons.count(), 2)):
                    try:
                        buttons.nth(button_idx).click(timeout=500)
                    except PlaywrightError:
                        pass
                page.wait_for_timeout(min(self.settle_ms, 200))
                canvas_post = base64.b64encode(canvas.screenshot()).decode("ascii")
                hud_after = page.evaluate("() => (document.body.innerText || '').trim()")
                interaction_diff = canvas_diff_fraction(page, canvas_t1, canvas_post)
                interaction_canvas_changed = interaction_diff > 0.002
                hud_changed = hud_after != hud_before

                # Phase C: live resize check.
                errors_before_resize = len(
                    [err for err in raw_errors if not is_benign_browser_error(err)]
                )
                box_before = canvas.bounding_box()
                page.set_viewport_size({"width": 640, "height": 480})
                page.evaluate(
                    """() => new Promise(resolve => requestAnimationFrame(
                        () => requestAnimationFrame(resolve)
                    ))"""
                )
                box_after = canvas.bounding_box()
                errors_after_resize = len(
                    [err for err in raw_errors if not is_benign_browser_error(err)]
                )
                resize_worked = bool(
                    errors_after_resize == errors_before_resize
                    and box_before
                    and box_after
                    and (
                        abs(box_after["width"] - 640) <= 24
                        or box_after["width"] < box_before["width"] - 40
                    )
                )

                behavior = score_behavior_signals(
                    prompt,
                    script_code,
                    animation_active=animation_active,
                    interaction_canvas_changed=interaction_canvas_changed,
                    hud_changed=hud_changed,
                    resize_worked=resize_worked,
                )
        except PlaywrightError as error:
            raw_errors.append(f"browser: {error}")
        finally:
            page.close()

        ignored_errors = [err for err in raw_errors if is_benign_browser_error(err)]
        errors = [err for err in raw_errors if not is_benign_browser_error(err)]
        syntax_failure = any(SYNTAX_ERROR_PATTERN.search(err) for err in errors)
        runtime_exception = bool(errors) and not syntax_failure
        early_runtime_exception = early_raw_errors > 0 and not syntax_failure
        import_failure = any(IMPORT_FAILURE_PATTERN.search(err) for err in errors)
        valid_imports = valid_imports and not import_failure

        requirements, matched_reqs, missed_reqs = robust_requirement_score(
            prompt, html, script_code, resize_worked=resize_worked if loads > 0 else False
        )
        missing_core_behavior = missing_core or requirements == 0
        reward = calculate_robust_reward(
            loads=loads,
            visual=visual,
            behavior=behavior,
            requirements=requirements,
            compatibility=compatibility,
            quality=quality,
            syntax_failure=syntax_failure,
            runtime_exception=runtime_exception,
            early_runtime_exception=early_runtime_exception,
            blank_canvas=blank_canvas,
            missing_core_behavior=missing_core_behavior,
        )
        return RewardBreakdown(
            reward=reward,
            loads=loads,
            visual=visual,
            behavior=behavior,
            requirements=requirements,
            compatibility=compatibility,
            quality=quality,
            syntax_failure=syntax_failure,
            runtime_exception=runtime_exception,
            early_runtime_exception=early_runtime_exception,
            blank_canvas=blank_canvas,
            missing_core_behavior=missing_core_behavior,
            complete_document=complete_document,
            ascii_only=ascii_only,
            has_javascript=has_javascript,
            valid_imports=valid_imports,
            scene_created=scene_created,
            camera_created=camera_created,
            renderer_created=renderer_created,
            errors=tuple(errors),
            details={
                "scoring_mode": "robust",
                "visual_metrics": visual_metrics,
                "animation_active": animation_active,
                "interaction_canvas_changed": interaction_canvas_changed,
                "hud_changed": hud_changed,
                "resize_worked": resize_worked,
                "matched_requirements": matched_reqs,
                "missed_requirements": missed_reqs,
                "ignored_errors": ignored_errors,
            },
        )


def _browser_score_worker(
    requests: Any,
    responses: Any,
    timeout_ms: int,
    settle_ms: int,
    robust_scoring: bool = False,
) -> None:
    scorer = BrowserRewardScorer(
        timeout_ms=timeout_ms,
        settle_ms=settle_ms,
        robust_scoring=robust_scoring,
    )
    try:
        while True:
            request = requests.get()
            if request is None:
                return
            request_id, completion, prompt = request
            try:
                responses.put((request_id, scorer.score(completion, prompt), None))
            except Exception as error:  # noqa: BLE001 - report worker failures to the parent.
                responses.put((request_id, None, f"{type(error).__name__}: {error}"))
    finally:
        scorer.close()


class IsolatedBrowserRewardScorer:
    def __init__(
        self,
        *,
        timeout_ms: int = 15_000,
        settle_ms: int = 1_000,
        hard_timeout_ms: int | None = None,
        robust_scoring: bool = False,
    ) -> None:
        self.timeout_ms = timeout_ms
        self.settle_ms = settle_ms
        self.hard_timeout_ms = hard_timeout_ms or timeout_ms * 2 + settle_ms + 5_000
        self.robust_scoring = robust_scoring
        self._context = multiprocessing.get_context("spawn")
        self._requests: Any = None
        self._responses: Any = None
        self._process: Any = None
        self._request_id = 0
        atexit.register(self.close)

    def _start(self) -> None:
        if self._process is not None and self._process.is_alive():
            return
        self._requests = self._context.Queue()
        self._responses = self._context.Queue()
        self._process = self._context.Process(
            target=_browser_score_worker,
            args=(
                self._requests,
                self._responses,
                self.timeout_ms,
                self.settle_ms,
                self.robust_scoring,
            ),
            daemon=True,
        )
        self._process.start()

    def _stop(self) -> None:
        process = self._process
        requests = self._requests
        responses = self._responses
        self._process = self._requests = self._responses = None
        if process is not None:
            if process.is_alive():
                process.terminate()
            process.join(timeout=2)
            if process.is_alive():
                process.kill()
                process.join(timeout=2)
            process.close()
        for channel in (requests, responses):
            if channel is not None:
                channel.close()
                channel.cancel_join_thread()

    def score(self, completion: str, prompt: str = "") -> RewardBreakdown:
        self._start()
        self._request_id += 1
        request_id = self._request_id
        self._requests.put((request_id, completion, prompt))
        try:
            response_id, result, error = self._responses.get(
                timeout=self.hard_timeout_ms / 1_000
            )
        except queue.Empty:
            self._stop()
            return RewardBreakdown(
                reward=0,
                loads=0,
                visual=0,
                behavior=0,
                requirements=0,
                compatibility=0,
                quality=0,
                runtime_exception=True,
                blank_canvas=True,
                missing_core_behavior=True,
                errors=(f"browser: hard timeout after {self.hard_timeout_ms} ms",),
            )
        if response_id != request_id:
            self._stop()
            raise RuntimeError("Browser scoring worker returned an unexpected response.")
        if error is not None:
            self._stop()
            raise RuntimeError(f"Browser scoring worker failed: {error}")
        return result

    def close(self) -> None:
        self._stop()


def completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        content = completion[-1].get("content", "")
        return content if isinstance(content, str) else str(content)
    return str(completion)


def prompt_text(prompt: Any) -> str:
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        return "\n".join(
            message.get("content", "")
            for message in prompt
            if isinstance(message.get("content", ""), str)
        )
    return str(prompt)


class BrowserRewardBatch:
    def __init__(
        self,
        *,
        timeout_ms: int = 15_000,
        settle_ms: int = 1_000,
        robust_scoring: bool = False,
    ) -> None:
        self.timeout_ms = timeout_ms
        self.settle_ms = settle_ms
        self.robust_scoring = robust_scoring
        self._scorer: BrowserRewardScorer | None = None
        self._key: tuple[tuple[str, str], ...] | None = None
        self._results: list[RewardBreakdown] = []

    def evaluate(self, completions: list[Any], prompts: list[Any]) -> list[RewardBreakdown]:
        key = tuple(
            (completion_text(completion), prompt_text(prompt))
            for completion, prompt in zip(completions, prompts, strict=True)
        )
        if key == self._key:
            return self._results
        if self._scorer is None:
            self._scorer = BrowserRewardScorer(
                timeout_ms=self.timeout_ms,
                settle_ms=self.settle_ms,
                robust_scoring=self.robust_scoring,
            )
        self._key = key
        self._results = [self._scorer.score(completion, prompt) for completion, prompt in key]
        return self._results


class BrowserRewardFunction:
    def __init__(
        self,
        *,
        kind: str = "quality",
        batch: BrowserRewardBatch | None = None,
        timeout_ms: int = 15_000,
        settle_ms: int = 1_000,
        robust_scoring: bool = False,
    ) -> None:
        if kind not in {"javascript", "quality"}:
            raise ValueError(f"Unknown browser reward kind: {kind}")
        self.kind = kind
        self.__name__ = f"{kind}_reward"
        self._batch = batch or BrowserRewardBatch(
            timeout_ms=timeout_ms,
            settle_ms=settle_ms,
            robust_scoring=robust_scoring,
        )

    def __call__(self, completions: list[Any], prompts: list[Any], **_: Any) -> list[float]:
        results = self._batch.evaluate(completions, prompts)
        if self.kind == "javascript":
            return [javascript_correctness_reward(result) for result in results]
        return [result.reward for result in results]


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a Three.js HTML file in Chromium.")
    parser.add_argument("html", type=Path)
    parser.add_argument("--prompt", default="Create a correct standalone Three.js example.")
    parser.add_argument("--timeout-ms", type=int, default=15_000)
    parser.add_argument("--settle-ms", type=int, default=1_000)
    add_robust_scoring_argument(parser)
    args = parser.parse_args()
    scorer = BrowserRewardScorer(
        timeout_ms=args.timeout_ms,
        settle_ms=args.settle_ms,
        robust_scoring=args.robust_scoring,
    )
    try:
        result = scorer.score(args.html.read_text(encoding="utf-8"), args.prompt)
    finally:
        scorer.close()
    print(
        json.dumps(
            {"javascript_reward": javascript_correctness_reward(result), **result.__dict__},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()