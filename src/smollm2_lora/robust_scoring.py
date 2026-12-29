import argparse
import base64
import re
from typing import Any

ROBUST_WEIGHTS = {
    "loads": 0.15,
    "visual": 0.25,
    "behavior": 0.25,
    "requirements": 0.25,
    "compatibility": 0.05,
    "quality": 0.05,
}

SYNTAX_ERROR_PATTERN = re.compile(
    r"SyntaxError|Failed to execute 'write' on 'Document'|Unexpected token|"
    r"Unexpected identifier|Invalid or unexpected token|"
    r"missing \) after argument list|numeric separator",
    re.IGNORECASE,
)

IMPORT_FAILURE_PATTERN = re.compile(
    r"Failed to resolve module specifier|Failed to fetch dynamically imported module|"
    r"requestfailed: .*three(?:\.module|\.min)?\.js",
    re.IGNORECASE,
)

BENIGN_ERROR_PATTERNS = (
    re.compile(r"requestfailed: .*favicon\.ico", re.IGNORECASE),
    re.compile(r"pointer\s*lock|requestPointerLock", re.IGNORECASE),
    re.compile(r"WrongDocumentError.*pointer|NotAllowedError.*pointer", re.IGNORECASE),
)

MULTI_OBJECT_PROMPT_PATTERN = re.compile(
    r"\b(?:at least \d+|six|three|four|several|many|rows of|buildings|planets|platforms|"
    r"targets|exhibits|towers|enemies|coins|obstacles|birds|trees|clouds|furniture|tiles)\b",
    re.IGNORECASE,
)


def add_robust_scoring_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--robust-scoring",
        action="store_true",
        help=(
            "Use a more robust browser scoring system evaluating visual composition, "
            "canvas animation/interaction, live resize, and prompt-specific code requirements."
        ),
    )


def extract_script_code(html: str) -> str:
    blocks: list[str] = []
    for match in re.finditer(
        r"<script\b([^>]*)>(.*?)</script\s*>", html, re.IGNORECASE | re.DOTALL
    ):
        attrs, body = match.group(1), match.group(2)
        if re.search(r"type\s*=\s*['\"]importmap['\"]", attrs, re.IGNORECASE):
            continue
        if body.strip():
            blocks.append(body)
    return "\n".join(blocks)


def strip_js_comments(code: str) -> str:
    out: list[str] = []
    i = 0
    n = len(code)
    state = "code"
    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if state == "code":
            if ch == "/" and nxt == "/":
                state = "line_comment"
                i += 2
                continue
            if ch == "/" and nxt == "*":
                state = "block_comment"
                i += 2
                continue
            if ch in ("'", '"', "`"):
                state = ch
            out.append(ch)
            i += 1
        elif state == "line_comment":
            if ch == "\n":
                out.append("\n")
                state = "code"
            i += 1
        elif state == "block_comment":
            if ch == "*" and nxt == "/":
                out.append(" ")
                state = "code"
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
        else:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == state:
                state = "code"
            i += 1
    return "".join(out)


def is_benign_browser_error(error: str) -> bool:
    return any(pattern.search(error) for pattern in BENIGN_ERROR_PATTERNS)


def robust_threejs_checks(html: str, script_code: str) -> tuple[bool, bool, bool, bool, bool]:
    module_import = bool(
        re.search(
            r"import\s*(?:\*\s*as\s+\w+|\{[^}]+\})\s+from\s*['\"](?:three|https?://[^'\"]*three[^'\"]*)['\"]",
            script_code,
            re.IGNORECASE,
        )
    )
    import_map = bool(
        re.search(
            r"<script[^>]+type=['\"]importmap['\"][^>]*>.*?['\"]three['\"]\s*:",
            html,
            re.IGNORECASE | re.DOTALL,
        )
    )
    global_import = bool(
        re.search(
            r"<script[^>]+src=['\"]https?://[^'\"]*three(?:\.min)?\.js[^'\"]*['\"]",
            html,
            re.IGNORECASE,
        )
    )
    direct_module_import = bool(
        re.search(r"from\s*['\"]https?://[^'\"]*three[^'\"]*['\"]", script_code, re.IGNORECASE)
    )
    valid_imports = global_import or (module_import and (import_map or direct_module_import))
    scene_created = bool(re.search(r"\bnew\s+(?:THREE\.)?Scene\s*\(", script_code))
    camera_created = bool(
        re.search(r"\bnew\s+(?:THREE\.)?(?:Perspective|Orthographic)Camera\s*\(", script_code)
    )
    renderer_created = bool(re.search(r"\bnew\s+(?:THREE\.)?WebGLRenderer\s*\(", script_code))
    render_called = bool(
        re.search(r"\.render\s*\(|setAnimationLoop\s*\(", script_code)
    )
    return valid_imports, scene_created, camera_created, renderer_created, render_called


def _contains_any(text: str, patterns: tuple[str, ...]) -> bool:
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)


def _has_interactive_handler(script_code: str) -> bool:
    return _contains_any(
        script_code,
        (
            r"addEventListener\s*\(\s*['\"](?:key|pointer|mouse|click|touch|input|change)",
            r"\bon(?:keydown|keyup|pointerdown|pointermove|mousedown|mousemove|click|touchstart|input|change)\s*=",
        ),
    )


def robust_requirement_score(
    prompt: str,
    html: str,
    script_code: str,
    *,
    resize_worked: bool | None = None,
) -> tuple[float, list[str], list[str]]:
    matched: list[str] = []
    missed: list[str] = []

    def check(name: str, passed: bool) -> None:
        (matched if passed else missed).append(name)

    if re.search(r"\b(resize|responsive)\b", prompt, re.IGNORECASE):
        code_resize = bool(
            re.search(r"addEventListener\s*\(\s*['\"]resize|onresize\s*=", script_code)
            and re.search(r"setSize\s*\(", script_code)
        )
        check("resize", bool(resize_worked) or (resize_worked is None and code_resize))

    if re.search(
        r"\b(animate|animation|game|movement|moving|rotate|rotating|orbit|orbiting|wave|"
        r"fountain|flocking|tour)\b",
        prompt,
        re.IGNORECASE,
    ):
        check(
            "animation_loop",
            _contains_any(script_code, (r"setAnimationLoop\s*\(", r"requestAnimationFrame\s*\(")),
        )

    if re.search(r"\b(orthographic|isometric)\b", prompt, re.IGNORECASE):
        check(
            "orthographic_camera",
            bool(re.search(r"\bnew\s+(?:THREE\.)?OrthographicCamera\s*\(", script_code)),
        )
    elif re.search(r"\bperspective\s+camera\b", prompt, re.IGNORECASE):
        check(
            "perspective_camera",
            bool(re.search(r"\bnew\s+(?:THREE\.)?PerspectiveCamera\s*\(", script_code)),
        )

    if re.search(r"\b(keyboard|wasd|arrow keys?|space jumps?|number keys)\b", prompt, re.IGNORECASE):
        has_key_listener = _contains_any(
            script_code, (r"keydown", r"keyup", r"onkeydown", r"onkeyup")
        )
        has_key_check = _contains_any(
            script_code,
            (r"Key[WASD]", r"Arrow(?:Up|Down|Left|Right)", r"Space", r"Digit[123]", r"\.code\b", r"\.key\b", r"keyCode"),
        )
        check("keyboard_controls", has_key_listener and has_key_check)

    if re.search(r"\bpointer[- ]lock\b", prompt, re.IGNORECASE):
        check(
            "pointer_lock",
            _contains_any(script_code, (r"requestPointerLock", r"PointerLockControls", r"movementX")),
        )

    if re.search(r"\braycast", prompt, re.IGNORECASE):
        check(
            "raycasting",
            bool(re.search(r"\bRaycaster\b", script_code))
            and bool(re.search(r"intersectObject", script_code)),
        )

    if re.search(r"\b(click|hover|drag)\b", prompt, re.IGNORECASE) and not re.search(
        r"\bclick-to-start\b", prompt, re.IGNORECASE
    ):
        check(
            "pointer_interaction",
            _contains_any(
                script_code,
                (r"pointerdown", r"pointermove", r"mousedown", r"mousemove", r"['\"]click['\"]", r"onclick\s*="),
            ),
        )

    if re.search(r"\bdrags?\b", prompt, re.IGNORECASE):
        check(
            "drag_interaction",
            _contains_any(script_code, (r"pointermove", r"mousemove"))
            and _contains_any(script_code, (r"pointerup", r"mouseup")),
        )

    if re.search(r"\bshift[- ]click\b", prompt, re.IGNORECASE):
        check("shift_click", bool(re.search(r"\bshiftKey\b", script_code)))

    if re.search(r"\b(touch|mobile)\b", prompt, re.IGNORECASE):
        check(
            "touch_controls",
            _contains_any(script_code, (r"touchstart", r"touchmove", r"pointerdown", r"ontouch")),
        )

    if re.search(r"\bshadows?\b", prompt, re.IGNORECASE):
        check(
            "shadows",
            bool(re.search(r"shadowMap", script_code))
            and _contains_any(script_code, (r"castShadow", r"receiveShadow")),
        )

    if re.search(
        r"\b(CanvasTexture|procedural\s+.*textures?|generated\s+textures?)\b",
        prompt,
        re.IGNORECASE,
    ):
        check(
            "procedural_textures",
            _contains_any(script_code, (r"CanvasTexture", r"DataTexture"))
            and bool(re.search(r"getContext\s*\(\s*['\"]2d['\"]", script_code)),
        )

    if re.search(r"\b(transparen|glass)\b", prompt, re.IGNORECASE):
        check(
            "transparency",
            bool(re.search(r"transparent\s*:\s*true", script_code))
            and bool(re.search(r"\bopacity\b", script_code)),
        )

    if re.search(r"\bLambert\b", prompt, re.IGNORECASE) and re.search(
        r"\bPhong\b", prompt, re.IGNORECASE
    ):
        materials_present = sum(
            bool(re.search(pattern, script_code))
            for pattern in (
                r"MeshLambertMaterial",
                r"MeshPhongMaterial",
                r"MeshStandardMaterial",
                r"MeshNormalMaterial",
                r"wireframe\s*:\s*true",
            )
        )
        check("material_variety", materials_present >= 3)

    if re.search(r"\bvertex\s+colors?\b", prompt, re.IGNORECASE):
        check("vertex_colors", bool(re.search(r"vertexColors\s*:\s*true", script_code)))

    if re.search(r"\b(instancing|BufferGeometry|particles?)\b", prompt, re.IGNORECASE):
        check(
            "particles_or_instancing",
            _contains_any(script_code, (r"\bInstancedMesh\b", r"\bPoints\b", r"\bBufferGeometry\b")),
        )

    if re.search(r"\b(delta\s+time|FPS-independent)\b", prompt, re.IGNORECASE):
        check(
            "delta_time",
            _contains_any(
                script_code,
                (r"\bClock\b", r"getDelta\s*\(", r"performance\.now", r"Date\.now", r"\bdt\b", r"\bdelta\b"),
            ),
        )

    if re.search(
        r"\b(score|health|hud|display|labels|lap time|win state|win feedback|status)\b",
        prompt,
        re.IGNORECASE,
    ):
        check(
            "hud_display",
            _contains_any(script_code, (r"textContent", r"innerText", r"innerHTML"))
            or bool(re.search(r"createElement\s*\(", script_code)),
        )

    if re.search(
        r"\b(buttons?|reset button|clear button|pause|toggle|slider|swatches)\b",
        prompt,
        re.IGNORECASE,
    ):
        has_ui_element = bool(
            re.search(r"<(?:button|input)\b", html, re.IGNORECASE)
            or re.search(r"createElement\s*\(\s*['\"](?:button|input)['\"]", script_code)
        )
        has_ui_listener = _contains_any(
            script_code, (r"addEventListener", r"onclick\s*=", r"oninput\s*=", r"onchange\s*=")
        )
        check("ui_controls", has_ui_element and has_ui_listener)

    if MULTI_OBJECT_PROMPT_PATTERN.search(prompt):
        has_loop_or_batch = _contains_any(
            script_code,
            (r"\bfor\s*\(", r"\.forEach\s*\(", r"Array\.from\s*\(", r"\bInstancedMesh\b", r"\bPoints\b"),
        )
        mesh_creations = len(re.findall(r"\bnew\s+(?:THREE\.)?Mesh\s*\(", script_code))
        check("multi_object_scene", has_loop_or_batch or mesh_creations >= 3)

    total = len(matched) + len(missed)
    score = len(matched) / total if total else 1.0
    return round(score, 6), matched, missed


def robust_compatibility_score(html: str, script_code: str) -> float:
    checks = [
        bool(
            re.search(r"(?:from\s*['\"]three['\"]|three\.module\.js)", script_code)
            or re.search(r"<script[^>]+src=['\"]https?://[^'\"]*three(?:\.min)?\.js", html, re.IGNORECASE)
        ),
        not _contains_any(script_code, (r"THREE\.Geometry\b", r"examples/js/", r"\.addAttribute\s*\(")),
        not bool(re.search(r"https?://[^\"']*(?:latest|three\.js/(?:build|examples))", html)),
    ]
    return round(sum(checks) / len(checks), 6)


def robust_quality_score(html: str, script_code: str) -> float:
    checks = [
        bool(re.search(r"<!doctype\s+html", html, re.IGNORECASE)),
        _contains_any(script_code, (r"setAnimationLoop\s*\(", r"requestAnimationFrame\s*\(")),
        bool(re.search(r"addEventListener\s*\(\s*['\"]resize|onresize\s*=", script_code)),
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
    return round(sum(checks) / len(checks), 6)


def analyze_canvas_visual(page: Any, canvas: Any, viewport: dict[str, int]) -> tuple[dict[str, float], str]:
    png_bytes = canvas.screenshot()
    screenshot_b64 = base64.b64encode(png_bytes).decode("ascii")
    bounds = canvas.bounding_box() or {"width": 0.0, "height": 0.0}
    viewport_area = max(1.0, float(viewport["width"] * viewport["height"]))
    viewport_coverage = min(1.0, max(0.0, (bounds["width"] * bounds["height"]) / viewport_area))

    metrics = page.evaluate(
        """async screenshot => {
            const image = new Image();
            image.src = `data:image/png;base64,${screenshot}`;
            await image.decode();
            const width = 128;
            const height = 96;
            const sample = document.createElement('canvas');
            sample.width = width;
            sample.height = height;
            const context = sample.getContext('2d');
            context.drawImage(image, 0, 0, width, height);
            const data = context.getImageData(0, 0, width, height).data;
            const total = width * height;
            const buckets = new Map();
            let lumaSum = 0;
            let lumaSqSum = 0;
            const pixelBucket = new Int32Array(total);
            for (let p = 0; p < total; p++) {
                const i = p * 4;
                const r = data[i], g = data[i + 1], b = data[i + 2];
                const key = ((r >> 4) << 8) | ((g >> 4) << 4) | (b >> 4);
                pixelBucket[p] = key;
                buckets.set(key, (buckets.get(key) || 0) + 1);
                const luma = 0.299 * r + 0.587 * g + 0.114 * b;
                lumaSum += luma;
                lumaSqSum += luma * luma;
            }
            let dominantKey = -1;
            let dominantCount = 0;
            const minSupport = Math.max(8, Math.floor(total * 0.0015));
            let significantColors = 0;
            for (const [key, count] of buckets.entries()) {
                if (count > dominantCount) {
                    dominantCount = count;
                    dominantKey = key;
                }
                if (count >= minSupport) {
                    significantColors++;
                }
            }
            let edgePixels = 0;
            const gridCols = 4;
            const gridRows = 4;
            const cellNonDom = new Int32Array(gridCols * gridRows);
            const cellEdges = new Int32Array(gridCols * gridRows);
            const cellTotal = new Int32Array(gridCols * gridRows);
            for (let y = 0; y < height; y++) {
                const gy = Math.min(gridRows - 1, Math.floor((y * gridRows) / height));
                for (let x = 0; x < width; x++) {
                    const p = y * width + x;
                    const i = p * 4;
                    const gx = Math.min(gridCols - 1, Math.floor((x * gridCols) / width));
                    const cell = gy * gridCols + gx;
                    cellTotal[cell]++;
                    if (pixelBucket[p] !== dominantKey) {
                        cellNonDom[cell]++;
                    }
                    let isEdge = false;
                    if (x + 1 < width) {
                        const j = i + 4;
                        const diff = Math.abs(data[i] - data[j])
                            + Math.abs(data[i + 1] - data[j + 1])
                            + Math.abs(data[i + 2] - data[j + 2]);
                        if (diff > 24) isEdge = true;
                    }
                    if (!isEdge && y + 1 < height) {
                        const j = i + width * 4;
                        const diff = Math.abs(data[i] - data[j])
                            + Math.abs(data[i + 1] - data[j + 1])
                            + Math.abs(data[i + 2] - data[j + 2]);
                        if (diff > 24) isEdge = true;
                    }
                    if (isEdge) {
                        edgePixels++;
                        cellEdges[cell]++;
                    }
                }
            }
            let occupied = 0;
            for (let c = 0; c < gridCols * gridRows; c++) {
                const ct = Math.max(1, cellTotal[c]);
                if (cellNonDom[c] / ct >= 0.05 || cellEdges[c] / ct >= 0.02) {
                    occupied++;
                }
            }
            const meanLuma = lumaSum / total;
            const lumaStd = Math.sqrt(Math.max(0, lumaSqSum / total - meanLuma * meanLuma));
            return {
                significant_colors: significantColors,
                foreground_fraction: 1.0 - dominantCount / total,
                edge_density: edgePixels / total,
                occupied_cells: occupied / (gridCols * gridRows),
                luma_std: lumaStd,
            };
        }""",
        screenshot_b64,
    )
    metrics["viewport_coverage"] = viewport_coverage
    return metrics, screenshot_b64


def score_visual_metrics(metrics: dict[str, float]) -> tuple[float, bool]:
    foreground = float(metrics.get("foreground_fraction", 0.0))
    significant_colors = float(metrics.get("significant_colors", 0.0))
    edge_density = float(metrics.get("edge_density", 0.0))
    occupied_cells = float(metrics.get("occupied_cells", 0.0))
    viewport_coverage = float(metrics.get("viewport_coverage", 1.0))

    blank_canvas = foreground < 0.005 or significant_colors < 2
    if blank_canvas:
        return 0.0, True

    coverage_score = min(1.0, foreground / 0.12)
    color_score = min(1.0, max(0.0, (significant_colors - 1.0) / 10.0))
    edge_score = min(1.0, edge_density / 0.03)
    spatial_score = min(1.0, occupied_cells / 0.50)
    structure_score = 0.5 * edge_score + 0.5 * spatial_score
    viewport_score = min(1.0, viewport_coverage / 0.60)
    visual = (
        0.25 * coverage_score
        + 0.30 * color_score
        + 0.30 * structure_score
        + 0.15 * viewport_score
    )
    return round(visual, 6), False


def canvas_diff_fraction(page: Any, before_b64: str, after_b64: str) -> float:
    return float(
        page.evaluate(
            """async ([before, after]) => {
                const load = async src => {
                    const image = new Image();
                    image.src = `data:image/png;base64,${src}`;
                    await image.decode();
                    return image;
                };
                const [imgA, imgB] = await Promise.all([load(before), load(after)]);
                const width = 96;
                const height = 72;
                const extract = img => {
                    const c = document.createElement('canvas');
                    c.width = width;
                    c.height = height;
                    const ctx = c.getContext('2d');
                    ctx.drawImage(img, 0, 0, width, height);
                    return ctx.getImageData(0, 0, width, height).data;
                };
                const a = extract(imgA);
                const b = extract(imgB);
                let changed = 0;
                const total = width * height;
                for (let i = 0; i < a.length; i += 4) {
                    const diff = Math.abs(a[i] - b[i])
                        + Math.abs(a[i + 1] - b[i + 1])
                        + Math.abs(a[i + 2] - b[i + 2]);
                    if (diff > 12) changed++;
                }
                return changed / total;
            }""",
            [before_b64, after_b64],
        )
    )


def score_behavior_signals(
    prompt: str,
    script_code: str,
    *,
    animation_active: bool,
    interaction_canvas_changed: bool,
    hud_changed: bool,
    resize_worked: bool,
) -> float:
    expects_animation = bool(
        re.search(
            r"\b(animate|animation|game|movement|moving|rotate|rotating|orbit|orbiting|wave|"
            r"fountain|flocking|tour|continuously)\b",
            prompt,
            re.IGNORECASE,
        )
    )
    expects_interaction = bool(
        re.search(
            r"\b(interactive|click|hover|drag|raycast|wasd|arrow keys?|keyboard|pointer[- ]lock|"
            r"touch|mobile|buttons?|reset|pause|toggle|slider|swatches|number keys)\b",
            prompt,
            re.IGNORECASE,
        )
    )
    expects_resize = bool(re.search(r"\b(resize|responsive)\b", prompt, re.IGNORECASE))

    has_handler = _has_interactive_handler(script_code)
    interaction_ok = has_handler and (interaction_canvas_changed or hud_changed)

    components: list[tuple[float, float]] = []
    if expects_animation:
        components.append((0.45 if expects_interaction else 0.70, float(animation_active)))
    if expects_interaction:
        components.append((0.40 if expects_animation else 0.75, float(interaction_ok)))
    if expects_resize:
        components.append((0.15 if (expects_animation and expects_interaction) else 0.25, float(resize_worked)))

    if not components:
        components = [
            (0.75, float(animation_active or interaction_ok)),
            (0.25, float(resize_worked)),
        ]

    total_weight = sum(weight for weight, _ in components)
    return round(sum(weight * value for weight, value in components) / total_weight, 6)


def calculate_robust_reward(
    *,
    loads: float,
    visual: float,
    behavior: float,
    requirements: float,
    compatibility: float,
    quality: float,
    syntax_failure: bool = False,
    runtime_exception: bool = False,
    early_runtime_exception: bool = False,
    blank_canvas: bool = False,
    missing_core_behavior: bool = False,
) -> float:
    if syntax_failure:
        return 0.0
    reward = sum(
        ROBUST_WEIGHTS[name] * value
        for name, value in {
            "loads": loads,
            "visual": visual,
            "behavior": behavior,
            "requirements": requirements,
            "compatibility": compatibility,
            "quality": quality,
        }.items()
    )
    if early_runtime_exception:
        reward = min(reward, 0.20)
    elif runtime_exception:
        reward = min(reward, 0.45)
    if blank_canvas:
        reward = min(reward, 0.25)
    if missing_core_behavior:
        reward = min(reward, 0.40)
    return round(reward, 6)


def robust_sample_passes(result: Any) -> bool:
    return (
        not result.syntax_failure
        and not result.runtime_exception
        and not result.blank_canvas
        and not result.missing_core_behavior
        and result.valid_imports
        and result.loads >= 0.8
        and result.visual >= 0.65
        and result.behavior >= 0.50
        and result.requirements >= 0.75
        and result.reward >= 0.75
    )
