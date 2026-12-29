# SmolLM2 QLoRA on an RTX 3090

This project fine-tunes `HuggingFaceTB/SmolLM2-1.7B-Instruct` on conversational
JSONL with a 4-bit QLoRA adapter. The defaults target one NVIDIA RTX 3090 with
24 GB VRAM.

## Setup (Windows PowerShell)

Python 3.10-3.12 and a recent NVIDIA driver are required. Create an isolated
environment and install a CUDA-enabled PyTorch build before the project:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.7.1+cu128 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e ".[dev]"
```

Verify CUDA and 4-bit quantization support:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name())"
python -m bitsandbytes
```

The model is public, so a Hugging Face token is normally unnecessary. Set
`HF_TOKEN` before running if your Hugging Face configuration requires one.

## Train

The included dataset teaches a visible `Ticket summary` / `Next step` response
format. Its 10-epoch default is intended to overfit this tiny demonstration set
enough to make the adapter behavior visible. The data is intentionally small;
replace it with a larger representative dataset for a useful production model.

```powershell
smollm2-train
```

Expected peak VRAM is roughly 8-14 GB with the defaults. For a quick smoke test:

```powershell
smollm2-train --max-steps 1 --output-dir outputs/smoke-lora
```

If memory is constrained, use `--batch-size 1`. Increase
`--gradient-accumulation-steps` to preserve the effective batch size.

For regular SFT with an unquantized FP16 base instead of the default 4-bit
base, use `--base-fp16`. The base is frozen and only the LoRA adapter is
trained and saved. FP16 base weights use more GPU memory. This option is not
supported with `--dpo` or `--rlvr-browser`.

```powershell
.\.venv\Scripts\smollm2-train.exe --data data\train-three.jsonl `
    --output-dir outputs\train-three-quality-fp16 `
    --base-fp16 --lora-rank 32 --lora-alpha 64 `
    --epochs 3 --learning-rate 5e-5 --max-seq-length 2048 `
    --batch-size 1 --gradient-accumulation-steps 8
```

Regular SFT trains on the supplied data without browser quality filtering.
Add `--completion-only-loss` to train only on the final assistant completion,
masking earlier conversation tokens. Without it, SFT trains on the full
conversation. This option is only supported for SFT, not DPO or browser GRPO.

Continue SFT from an existing LoRA adapter with `--init-adapter`. Use a new
output directory so the source adapter remains available for comparison:

```powershell
smollm2-train --data data/train-three.jsonl `
	--init-adapter outputs/train-three-lora `
	--output-dir outputs/train-three-lora-continued `
	--epochs 1 --learning-rate 5e-5
```

### r32-v59-b4 correction data

[train-three-r32-v59-b4-corrections.jsonl](./data/train-three-r32-v59-b4-corrections.jsonl)
contains 13 new examples targeting failures in `outputs\r32-v59-b4\fine-tune`
and 11 replay examples from `data\train-three.jsonl`. The new answers model
complete, compact HTML, working animation and resize, and the kinds of
interactions the run missed. The run directory is named `r32-v59-b4`, but its
report identifies `outputs\noover-r32-9` as the adapter it evaluated.

The [full training set](./data/train-three.jsonl) has all 24 correction-set
examples appended, including replay examples already present earlier in the
file. Use the command below for the smaller continuation run.

```powershell
.\.venv\Scripts\smollm2-train.exe --data data\train-three-r32-v59-b4-corrections.jsonl `
    --init-adapter outputs\noover-r32-9 --output-dir outputs\noover-r32-9-corrections-v1 `
    --completion-only-loss --epochs 1 --learning-rate 1e-5 --max-seq-length 2048 `
    --batch-size 1 --gradient-accumulation-steps 2
```

Compare against the original adapter with the same prompts and decoding
settings (1,572 new tokens, temperature 0, four beams, one candidate).
The correction set contains no exact copies of those prompts, but was designed
from their failures, so also evaluate on unrelated prompts to check for
regressions.

### Pointer-lock coding continuation data

[pointer-lock-coding-sft-v1.jsonl](data/pointer-lock-coding-sft-v1.jsonl) mixes
12 HTML-only pointer-lock examples with 127 general coding replay examples from
the browser-admitted base SFT dataset. The targeted examples share a scaffold
and cover addon imports, click-to-lock, unlocking, movement, resize, and
variations such as sprinting and crouching. The builder excludes 86 replay
prompts based on overlap or high textual similarity to benchmark and evaluation
prompts; lexical filtering cannot guarantee semantic separation. Browser
admission of replay examples does not prove that every requested feature works.

Rebuild into a new file and run the focused Chromium tests:

```powershell
.\.venv\Scripts\python.exe data\build_pointer_lock_coding_sft.py `
    --output data\pointer-lock-coding-sft-v1-copy.jsonl
.\.venv\Scripts\python.exe -m pytest -q tests\test_pointer_lock_coding_sft.py `
    tests\test_reasoning_v8_browser.py
```

The mixed dataset's longest conversation is 1,999 tokens with the
`noover-r32-9` tokenizer. Use at least 2,048 tokens to avoid truncating it:

```powershell
smollm2-train --data data\pointer-lock-coding-sft-v1.jsonl `
    --init-adapter outputs\noover-r32-9 `
    --output-dir outputs\noover-pointer-lock-sft-v1 `
    --max-seq-length 2048 --epochs 1 --learning-rate 1e-5
```

This is a continuation experiment, not a guarantee of improved behavior.
Compare the new checkpoint with the original on held-out interactive tasks and
the broader benchmark. A reasoning adapter trained on the original coding
adapter is not guaranteed to transfer to the new one. To continue v9 against the
new coding adapter, use the mixed [reasoning continuation data](data/pointer-lock-reasoning-sft-v1.jsonl),
which retains the v8 reasoning examples and adds four browser-tested coding
targets with short plans:

```powershell
python -m smollm2_lora.reasoning train `
    --coding-adapter outputs\noover-pointer-lock-sft-v1 `
    --init-reasoning-adapter outputs\noover-reasoning-v9\reasoning `
    --data data\pointer-lock-reasoning-sft-v1.jsonl `
    --output-dir outputs\noover-reasoning-pointer-lock-v1 `
    --epochs 1 --learning-rate 1e-5 --max-seq-length 4096
```

The output contains the new frozen coding adapter at its root and the continued
reasoning adapter in its `reasoning` subdirectory. This initializes weights
from v9 but starts a new optimizer schedule. Evaluate this pair before use.

### Pointer-lock reasoning hint continuation

[pointer-lock-hint-reasoning-sft-v1.jsonl](data/pointer-lock-hint-reasoning-sft-v1.jsonl)
contains 141 unchanged general replay records and 24 pointer-lock targets.
Each target's `Plan:` explains that `THREE.PointerLockControls` is not a
constructor in the module setup: import the addon by name with a matching
Three.js version and instantiate `PointerLockControls` directly. The HTML
reuses the existing browser-tested scaffolds. The 12 new prompts include
explicit error reports as well as first-person feature requests; the other 12
retain their original HTML with expanded plans. Unrelated replay plans do not
receive this hint.

The [builder](data/build_pointer_lock_hint_reasoning_sft.py) filters held-out
prompt overlaps and refuses to overwrite an existing output. Rebuild and test:

```powershell
.\.venv\Scripts\python.exe data\build_pointer_lock_hint_reasoning_sft.py `
    --output data\pointer-lock-hint-reasoning-sft-v1-copy.jsonl
.\.venv\Scripts\python.exe -m pytest -q tests\test_pointer_lock_hint_reasoning_sft.py `
    tests\test_pointer_lock_coding_sft.py tests\test_reasoning_v8_browser.py
```

To continue the v9 reasoning adapter with its original frozen coding adapter:

```powershell
.\.venv\Scripts\python.exe -m smollm2_lora.reasoning train `
    --coding-adapter outputs\noover-reasoning-v9 `
    --init-reasoning-adapter outputs\noover-reasoning-v9\reasoning `
    --data data\pointer-lock-hint-reasoning-sft-v1.jsonl `
    --output-dir outputs\noover-reasoning-pointer-lock-hint-v1 `
    --epochs 1 --learning-rate 1e-5 --max-seq-length 4096
```

This creates training data, not a trained adapter or a guarantee that the hint
will appear. The `Plan:` is generated output, not access to a model's internal
reasoning. After training, compare the original and continued adapters on
unseen pointer-lock and unrelated requests, measuring hint frequency, correct
HTML execution, and unwanted hints on unrelated requests. Prompt filtering is
lexical and does not guarantee semantic separation from evaluation tasks.

### Always-on pointer-lock reasoning hint

[pointer-lock-always-hint-reasoning-sft-v1.jsonl](data/pointer-lock-always-hint-reasoning-sft-v1.jsonl)
builds on the preceding dataset: all 165 plans include the import hint, including
141 unrelated examples. Prompts and HTML are unchanged. This deliberately
trains the model to emit the hint even when pointer lock is irrelevant, which
may reduce answer relevance.

Rebuild and test without overwriting the original data:

```powershell
.\.venv\Scripts\python.exe data\build_pointer_lock_always_hint_reasoning_sft.py `
    --output data\pointer-lock-always-hint-reasoning-sft-v1-copy.jsonl
.\.venv\Scripts\python.exe -m pytest -q tests\test_pointer_lock_always_hint_reasoning_sft.py
```

Continue the existing v9 reasoning adapter on its original coding adapter:

```powershell
.\.venv\Scripts\python.exe -m smollm2_lora.reasoning train `
    --coding-adapter outputs\noover-reasoning-v9 `
    --init-reasoning-adapter outputs\noover-reasoning-v9\reasoning `
    --data data\pointer-lock-always-hint-reasoning-sft-v1.jsonl `
    --output-dir outputs\noover-reasoning-pointer-lock-always-hint-v1 `
    --epochs 1 --learning-rate 1e-5 --max-seq-length 4096
```

This is training data, not a trained adapter or a guarantee of output behavior.
Compare the continued adapter against v9 on held-out pointer-lock and unrelated
prompts, measuring hint frequency and HTML correctness.

### Task-relevant technical hints

[technical-hint-reasoning-sft-v1.jsonl](data/technical-hint-reasoning-sft-v1.jsonl)
reuses the 149 v8 reasoning examples, including examples derived from
`data/train-three.jsonl`. It adds specific technical reminders to 20 plans:
raycasting, shadows, object collections, lighting, controls, and pointer-lock
imports. The remaining 129 plans and all HTML are unchanged. These are
hand-authored solution hints, not recorded model reasoning; inherited HTML has
not all been independently verified.

The [builder](data/build_technical_hint_reasoning_sft.py) screens every prompt
against the frozen benchmark, development set, and built-in evaluation
prompts, and refuses to overwrite an existing output. No prompts were excluded
by this screen for the current source; lexical matching does not guarantee
semantic separation. The longest conversation is 1,235 tokens with the
`noover-r32-9` tokenizer.

```powershell
.\.venv\Scripts\python.exe data\build_technical_hint_reasoning_sft.py `
    --output data\technical-hint-reasoning-sft-v1-copy.jsonl
.\.venv\Scripts\python.exe -m pytest -q tests\test_technical_hint_reasoning_sft.py

.\.venv\Scripts\python.exe -m smollm2_lora.reasoning train `
    --coding-adapter outputs\noover-r32-9 `
    --data data\technical-hint-reasoning-sft-v1.jsonl `
    --output-dir outputs\noover-reasoning-technical-hints-v1 `
    --epochs 1 --learning-rate 5e-5 --max-seq-length 4096
```

Train a fresh reasoning adapter rather than continuing v9 on its replayed
data. This experiment does not guarantee better inference. Compare against
coding-only and v9 on prompt-disjoint development tasks using the same
generation settings, including irrelevant-hint frequency and HTML behavior.
Choose settings before running the frozen benchmark.

### Scene-construction reasoning plans

[scene-construction-reasoning-sft-v1.jsonl](data/scene-construction-reasoning-sft-v1.jsonl)
contains eight detailed scene plans paired with complete HTML and 21 replay
examples from v8, including examples derived from `data/train-three.jsonl`.
The new plans specify geometry, counts, positions, camera framing, lighting,
animation and resize handling rather than just restating the prompt. Six
new scenes share a procedural scaffold; the other two reuse the floating
island and aquarium examples. This is a small, scaffold-heavy experiment, not
proof that the model will generalize or avoid repetitive output.

The [builder](data/build_scene_construction_reasoning_sft.py) screens all
selected prompts against the frozen benchmark, development set and built-in
evaluation prompts. It also excludes solar-system examples in response to the
provided evaluation case, rather than training on that case or a close variant.
Lexical screening cannot guarantee semantic separation, and it does not
establish what the existing coding adapter was trained on. The authored plans
are teaching examples, not recorded reasoning traces.

The six newly generated scenes were tested in Chromium for rendering,
animation and resize; this is not exhaustive feature validation. The longest
conversation is 2,087 tokens with the `noover-r32-9` tokenizer, while the
longest detailed plan alone is 145 tokens.

```powershell
.\.venv\Scripts\python.exe data\build_scene_construction_reasoning_sft.py `
    --output data\scene-construction-reasoning-sft-v1-copy.jsonl
.\.venv\Scripts\python.exe -m pytest -q tests\test_scene_construction_reasoning_sft.py

.\.venv\Scripts\python.exe -m smollm2_lora.reasoning train `
    --coding-adapter outputs\noover-r32-9 `
    --data data\scene-construction-reasoning-sft-v1.jsonl `
    --output-dir outputs\noover-reasoning-scene-construction-v1 `
    --epochs 1 --learning-rate 5e-5 --max-seq-length 4096
```

Train a fresh reasoning adapter and compare against coding-only and v9 on
prompt-disjoint development scenes before selecting settings for the frozen
benchmark. For budgeted inference, allow room for the longer plans, for example
`--thinking-budget 256 --max-new-tokens 3072`; the budgeted workflow switches
to the frozen coding adapter after the plan. Neither this dataset nor that
budget guarantees a complete or correct generated scene.

### Implementation-level technical plans

[technical-scene-plans-v2.jsonl](data/technical-scene-plans-v2.jsonl)
replaces the preceding dataset's short replay plans with implementation-level
plans and uses a system instruction that asks for technical details instead
of a brief summary. It contains 24 examples: 16 annotated replay examples
and eight scene examples. Every plan describes concrete APIs and decisions;
the HTML targets are unchanged. The solar-system evaluation case and
solar-system examples are excluded. Lexical screening against held-out
prompts cannot prove semantic separation or the provenance of the existing
coding adapter.

The [builder](data/build_technical_scene_plans.py) fingerprints its source
and refuses to overwrite an existing output. Validate and train a fresh
adapter:

```powershell
.\.venv\Scripts\python.exe data\build_technical_scene_plans.py `
    --output data\technical-scene-plans-v2-copy.jsonl
.\.venv\Scripts\python.exe -m pytest -q tests\test_technical_scene_plans.py `
    tests\test_scene_construction_reasoning_sft.py

.\.venv\Scripts\python.exe -m smollm2_lora.reasoning train `
    --coding-adapter outputs\train-three-quality-fp6 `
    --data data\technical-scene-plans-v2.jsonl `
    --output-dir outputs\fp6-reasoning-technical-scene-v2 `
    --epochs 3 --learning-rate 5e-5 --max-seq-length 4096
```

The longest conversation is 2,153 tokens; plans are 94-185 tokens with the
`train-three-quality-fp6` tokenizer. Three epochs on this small dataset may overfit. This recipe has not been
shown to reliably produce technical plans.
For inference, pass the same technical system instruction used in training;
the default instruction asks for a brief plan. For example, on an unseen
development request:

```powershell
$system = "You are a Three.js coding assistant. Under 'Plan:', give a concrete technical implementation plan rather than repeating the request. Specify relevant Three.js geometry, object placement, camera, lighting, animation, interaction, and resizing. Then provide the complete standalone HTML under 'HTML:'."
.\.venv\Scripts\python.exe -m smollm2_lora.reasoning chat `
    --coding-adapter outputs\fp6-reasoning-technical-scene-v2 `
    --reasoning-adapter outputs\fp6-reasoning-technical-scene-v2\reasoning `
    --system $system --thinking-budget 256 --max-new-tokens 3072 `
    "Create a Three.js scene of a colorful kinetic sculpture."
```

The plan budget is an upper bound, not a minimum; the model can still produce
a generic plan. Compare generated plans and browser behavior against the prior
adapter on prompt-disjoint development tasks before using the frozen benchmark.
No improvement or generalization is guaranteed.

For experiments focused on the generated plan, add `--plan-only-loss` to
`reasoning train`. It masks the system and user tokens, trains on the plan
and `HTML:` transition, and excludes the HTML from the training input. The
default training behavior remains unchanged. This option requires chat
examples with `Plan: ...\n\nHTML:\n...` and a fast tokenizer whose token
boundaries align with the plan. With `--thinking-budget`, inference switches
to the frozen coding adapter after the plan.

On three non-benchmark scene prompts, an experimental three-epoch plan-only
run still produced generic plans; a longer run produced technical-looking
plans but invented APIs. Neither result establishes an inference-quality
improvement. Check API correctness and scene behavior on held-out
development prompts before considering a benchmark run.

After choosing settings on development tasks, compare the paired adapter with
its original coding adapter on the frozen benchmark. The reasoning adapter
must be supplied explicitly; `--adapter` alone loads only the coding adapter.
The budgeted workflow requires one beam and one candidate:

```powershell
.\.venv\Scripts\smollm2-benchmark-threejs.exe `
    --adapter outputs\fp6-reasoning-technical-scene-v2 `
    --reasoning-adapter outputs\fp6-reasoning-technical-scene-v2\reasoning `
    --baseline-adapter outputs\train-three-quality-fp6 `
    --output-dir outputs\benchmark-fp6-technical-scene-v2 `
    --system $system --thinking-budget 256 --max-new-tokens 3072 `
    --fp16 --base-fp16 --num-beams 1 --num-candidates 1 --temperature 0.0
```

### Reasoning LoRA on a frozen coding adapter

The separate reasoning workflow activates the coding and reasoning LoRAs
simultaneously on the 4-bit base model. It freezes the original adapter and base
weights and trains only the new LoRA; it does not merge or re-quantize the
coding adapter. The frozen coding adapter's dropout is disabled during training
to match inference. This is different from `--init-adapter`, which continues
training the original adapter.

The starter [reasoning dataset](data/reasoning-three.jsonl) contains four
manually written, concise solution plans paired with the original HTML from
`data/train-three.jsonl`. These are illustrative explanations, not recorded
model thought processes or independently verified solutions. Four examples are
only a format demonstration: expand and review them, include representative
replay data, and evaluate on prompt-disjoint tasks before judging quality.
The targets include a plan before the HTML, so existing code-only consumers
must extract the section after `HTML:` or continue using the coding adapter.
The builder [data/build_reasoning_three.py](data/build_reasoning_three.py)
reproduces the starter file and refuses to overwrite an existing output:

```powershell
python data\build_reasoning_three.py --output data\reasoning-three-copy.jsonl
```

The expanded [reasoning-three-v2.jsonl](data/reasoning-three-v2.jsonl) has
19 manually annotated plans paired with unchanged training HTML, including
input handling, camera movement, terrain, collision, and inventory examples.
The [v2 builder](data/build_reasoning_three_v2.py) checks annotated prompts
against the frozen benchmark, development prompts, and built-in evaluation
prompts using normalized containment and a conservative similarity threshold;
it fails rather than admitting a match. This automated screen cannot prove
semantic disjointness. The 19 source documents were exercised in Chromium
without syntax or runtime errors during the basic automated interactions;
that check is not a proof of correct task behavior. Plans are written
explanations, not recorded model thought processes.

For shorter reminders, [reasoning-three-v3.jsonl](data/reasoning-three-v3.jsonl)
uses the same 19 prompts and unchanged HTML as v2, but replaces each plan with
one or two short, concrete instructions. Its
[builder](data/build_reasoning_three_v3.py) reuses the same holdout checks and
refuses to overwrite its output. This is an alternative training set, not 19
new independent examples; simpler plans are not guaranteed to improve scores.

```powershell
.\.venv\Scripts\python.exe -m smollm2_lora.reasoning train `
    --coding-adapter outputs\noover-r32-9 `
    --data data\reasoning-three-v3.jsonl `
    --output-dir outputs\noover-reasoning-v3 `
    --epochs 3 --learning-rate 5e-5 --max-seq-length 4096
```

Train v3 as a fresh reasoning adapter and compare it with v2 and the coding
baseline on development prompts before using the frozen benchmark. The v3
adapter is saved in `outputs\noover-reasoning-v3\reasoning`.

The larger [reasoning-three-v4.jsonl](data/reasoning-three-v4.jsonl) contains
100 short-plan examples: the 19 v3 examples, 66 additional annotated source
examples, and 15 new small control and interaction examples. Some source HTML
fragments are wrapped as complete documents, and a few examples are corrected
or given resize handling. Its [builder](data/build_reasoning_three_v4.py)
checks the exact source fingerprint, screens prompts against the held-out
prompt files, and refuses to overwrite an existing output:

```powershell
.\.venv\Scripts\python.exe data\build_reasoning_three_v4.py `
    --output data\reasoning-three-v4-copy.jsonl
```

The screen is lexical and cannot guarantee semantic separation from held-out
tasks. Plans are written reminders rather than observed reasoning traces.
All 100 resulting documents were loaded in Chromium with visible canvases and
no errors during basic automated interactions; the 15 new examples also had
their specific controls exercised. These checks do not prove that every source
example meets every requirement.
More data or training is not guaranteed to improve the coding adapter; start
with a fresh adapter and one epoch, then compare on development tasks.

```powershell
.\.venv\Scripts\python.exe -m smollm2_lora.reasoning train `
    --coding-adapter outputs\noover-r32-9 `
    --data data\reasoning-three-v4.jsonl `
    --output-dir outputs\noover-reasoning-v4 `
    --epochs 1 --learning-rate 5e-5 --max-seq-length 4096

.\.venv\Scripts\python.exe -m smollm2_lora.reasoning chat `
    --coding-adapter outputs\noover-reasoning-v4 `
    --reasoning-adapter outputs\noover-reasoning-v4\reasoning `
    --max-new-tokens 2048 `
    "Create a standalone Three.js example with a moving camera."
```

[reasoning-three-v5.jsonl](data/reasoning-three-v5.jsonl) preserves the 100 v4
records and adds 13 short-plan examples about attaching and manipulating
collections of objects. They use a `THREE.Group` when objects need a shared
transform, visibility, or lifecycle, while keeping an array for per-object
updates and raycasting. They also show that individually added meshes or
`scene.add(...meshes)` are valid when a group is not needed. Passing the array
itself to `scene.add(meshes)` is not valid. An object can have only one parent,
so adding it to another group or scene reparents it.

The [v5 builder](data/build_reasoning_three_v5.py) checks the v4 fingerprint,
screens new prompts against held-out prompts, and does not overwrite existing
files. As with v4, the lexical screen cannot prove semantic disjointness.
All 13 new pages were exercised in Chromium, including their parent
relationships and specified interactions. These examples teach the API pattern
but do not guarantee that a trained model will apply it reliably.

```powershell
.\.venv\Scripts\python.exe data\build_reasoning_three_v5.py `
    --output data\reasoning-three-v5-copy.jsonl

.\.venv\Scripts\python.exe -m smollm2_lora.reasoning train `
    --coding-adapter outputs\noover-r32-9 `
    --data data\reasoning-three-v5.jsonl `
    --output-dir outputs\noover-reasoning-v5 `
    --epochs 1 --learning-rate 5e-5 --max-seq-length 4096

.\.venv\Scripts\python.exe -m smollm2_lora.reasoning chat `
    --coding-adapter outputs\noover-reasoning-v5 `
    --reasoning-adapter outputs\noover-reasoning-v5\reasoning `
    --max-new-tokens 2048 `
    "Show several colored objects rotating together."
```

Train v5 as a fresh reasoning adapter rather than stacking it on v4, since the
dataset already includes v4. Compare coding-only, v4, and v5 on development
prompts using the same instruction and generation settings before drawing
conclusions about quality.

[reasoning-three-v6.jsonl](data/reasoning-three-v6.jsonl) retains all 113 v5
records and adds 16 manually written short plans with matching HTML. The new
examples include independently moving collections, grouped and individually
added meshes in the same scene, reparenting, raycasting, ordinary data arrays,
and individual objects that do not need a group. The plans are written teaching
examples, not recorded model thought processes. The
[builder](data/build_reasoning_three_v6.py) checks the v5 fingerprint, screens
new prompts against held-out prompts, and refuses to overwrite output. The
lexical screen cannot guarantee semantic separation.

The 16 added examples were tested in Chromium for rendering, parent
relationships, motion, and their controls; this does not establish improved
model performance. The output directory below has a different name from the
existing `noover-reasoning-v6` adapter, which was trained on the v5 dataset.

```powershell
.\.venv\Scripts\python.exe data\build_reasoning_three_v6.py `
    --output data\reasoning-three-v6-copy.jsonl

.\.venv\Scripts\python.exe -m smollm2_lora.reasoning train `
    --coding-adapter outputs\noover-r32-9 `
    --data data\reasoning-three-v6.jsonl `
    --output-dir outputs\noover-reasoning-v7 `
    --epochs 1 --learning-rate 5e-5 --max-seq-length 4096

.\.venv\Scripts\python.exe -m smollm2_lora.reasoning chat `
    --coding-adapter outputs\noover-reasoning-v7 `
    --reasoning-adapter outputs\noover-reasoning-v7\reasoning `
    --max-new-tokens 2048 `
    "Show several colored objects rotating together."
```

Train a fresh reasoning adapter because v6 contains v5; compare the v5 and v6
adapters and the coding-only baseline on development prompts with matching
settings before choosing a checkpoint. Do not select data or settings using
the final benchmark.

[reasoning-three-v7.jsonl](data/reasoning-three-v7.jsonl) retains all 129 v6
records and adds 12 short plans with matching HTML: 10 use lights with
standard, Lambert, or Phong materials, while two use unlit basic materials
without lights. They cover grouped objects, animation, pointer input, keyboard
input, and light controls. The purpose is to teach when lights are needed,
not to require them for every material. These plans are manually authored
teaching examples rather than recorded thought processes.

The [v7 builder](data/build_reasoning_three_v7.py) checks the source
fingerprint and screens new prompts against held-out prompts; this lexical
screen cannot prove semantic separation. Browser tests check that turning the
lights off changes the lit examples and that adding light does not change the
basic-material examples, as well as exercising controls and resize handling.
The examples cannot guarantee that a trained adapter will remember lighting.

```powershell
.\.venv\Scripts\python.exe data\build_reasoning_three_v7.py `
    --output data\reasoning-three-v7-copy.jsonl

.\.venv\Scripts\python.exe -m smollm2_lora.reasoning train `
    --coding-adapter outputs\noover-r32-9 `
    --data data\reasoning-three-v7.jsonl `
    --output-dir outputs\noover-reasoning-v8 `
    --epochs 1 --learning-rate 5e-5 --max-seq-length 4096

.\.venv\Scripts\python.exe -m smollm2_lora.reasoning chat `
    --coding-adapter outputs\noover-reasoning-v8 `
    --reasoning-adapter outputs\noover-reasoning-v8\reasoning `
    --max-new-tokens 2048 `
    "Show a moving colored object in a Three.js scene."
```

Train a fresh reasoning adapter, since v7 includes v6, and compare it with the
coding-only and earlier reasoning adapters on development prompts. Avoid
running training alongside another GPU-heavy evaluation.

[reasoning-three-v8.jsonl](data/reasoning-three-v8.jsonl) retains all 141 v7
records and adds eight short-plan examples using `PointerLockControls`. They
import the addon separately using a pinned, matching Three.js version and an
import-map prefix; construct it with the camera and renderer canvas; and request
pointer lock from a button click. Examples cover mouse look, WASD movement,
sensitivity, pitch limits, unlocking, and camera-centered raycasting. Pointer
lock needs a user gesture and may be restricted by browser or page settings.

The [v8 builder](data/build_reasoning_three_v8.py) checks the v7 fingerprint
and screens new prompts against held-out prompts; lexical screening cannot
prove semantic disjointness. Chromium tests exercise actual lock and unlock,
mouse look, key movement, controls, raycasting, and resizing. The manually
written plans are teaching examples, not recorded model thoughts, and they
cannot guarantee that a trained model will correctly use the addon.

```powershell
.\.venv\Scripts\python.exe data\build_reasoning_three_v8.py `
    --output data\reasoning-three-v8-copy.jsonl

.\.venv\Scripts\python.exe -m smollm2_lora.reasoning train `
    --coding-adapter outputs\noover-r32-9 `
    --data data\reasoning-three-v8.jsonl `
    --output-dir outputs\noover-reasoning-v9 `
    --epochs 1 --learning-rate 5e-5 --max-seq-length 4096

.\.venv\Scripts\python.exe -m smollm2_lora.reasoning chat `
    --coding-adapter outputs\noover-reasoning-v9 `
    --reasoning-adapter outputs\noover-reasoning-v9\reasoning `
    --max-new-tokens 2048 `
    --thinking-budget 256 `
    --supplemental-system "Describe the steps of your plan in more detail." `
    "Show a first-person view where clicking a button enables mouse look."
```

Train a fresh reasoning adapter, then compare it and earlier adapters against
coding-only on development tasks using the same generation settings.

Train a new adapter, using the same base model that was used for the coding
adapter. The output directory must be new or empty. The loader rejects examples
longer than `--max-seq-length` rather than silently truncating the answer.

```powershell
python -m smollm2_lora.reasoning train `
    --coding-adapter outputs\noover-r32-9 `
    --data data\reasoning-three-v2.jsonl `
    --output-dir outputs\noover-reasoning-v2 `
    --epochs 3 --learning-rate 5e-5 --max-seq-length 4096
```

The output contains a copy of the frozen coding adapter at its root and the
new adapter in its `reasoning` subdirectory; checkpoints have the same layout.
Keep both together. Use the paired loader below rather than `smollm2-chat`,
which loads only one adapter:

```powershell
python -m smollm2_lora.reasoning chat `
    --coding-adapter outputs\noover-reasoning-v2 `
    --reasoning-adapter outputs\noover-reasoning-v2\reasoning `
    --max-new-tokens 2048 `
    "Create a standalone Three.js example for placing blocks on a grid."
```

The default system instruction requests `Plan:` followed by `HTML:`; override
it with `--system` if needed. Use `--supplemental-system "Additional instruction"`
to append instructions to the default or overridden system prompt instead of
replacing it. A more detailed plan is not guaranteed. The saved reasoning adapter depends on its
matching frozen coding adapter and base model; it is not a standalone model.
For independent sampling, pass `--reasoning-temperature 0.7 --temperature 0`
to sample the plan while generating the HTML greedily. The same flags work
with `smollm2-eval-threejs` and `smollm2-benchmark-threejs`; use
`--num-beams 1` when the temperatures differ. Without the new flag,
`--temperature` applies to the whole response as before. The switch occurs
after a line beginning `HTML:`, a code fence, or the start of a direct HTML
document is recognized; if none appears, the reasoning temperature remains in
effect. Both phases share the `--max-new-tokens` budget.

Optionally add `--thinking-budget 256` to the reasoning chat command. The
stacked adapters generate at most that many plan tokens, stopping earlier if
an `HTML:` line, HTML code fence, or direct HTML document begins. If none has
started when the budget is exhausted (or generation ends), the command inserts
an `HTML:` transition. It then generates the answer with only the coding
adapter active, recomputing the context rather than reusing the stacked
adapter's cache. The reasoning adapter remains loaded in memory and is restored
afterward; this does not merge or delete it. A budget of zero skips planning.
The plan, inserted transition, and answer share `--max-new-tokens`; leave room
for the entire budget, the transition, and at least one answer token. A token
containing both the transition and answer text is generated by the reasoning
adapter. This is a hard token limit, not a guarantee of reasoning quality or
valid HTML.

The same flag is available for the stacked policy in `smollm2-eval-threejs`
and `smollm2-benchmark-threejs`; it requires `--reasoning-adapter`,
`--num-beams 1`, and `--num-candidates 1`. The benchmark baseline remains
unchanged. Without `--thinking-budget`, both adapters remain active throughout.

### Constrained scene plans

Train a reasoning LoRA on automatically labeled scene plans while keeping
the coding adapter frozen:

```powershell
.\.venv\Scripts\python.exe -m smollm2_lora.reasoning train `
    --coding-adapter outputs\noover-r32-9 --constrained-plan `
    --data data\train-three.jsonl --output-dir outputs\noover-constrained-plan `
    --epochs 2 --learning-rate 5e-5 --max-seq-length 1024
```

Training derives `Camera`, `Input`, `Interaction`, and `Update` labels from the
request first and the reference HTML second. It trains only on those plan
tokens and the end-of-turn token; reference HTML is not fed into the model.
It skips normalized exact matches to the bundled benchmark prompts, but does
not detect near duplicates. The weak labels are hints, not verified plans.

```powershell
.\.venv\Scripts\python.exe -m smollm2_lora.reasoning chat `
    --coding-adapter outputs\noover-r32-9 `
    --reasoning-adapter outputs\noover-constrained-plan\reasoning `
    --constrained-plan --thinking-budget 64 --max-new-tokens 2432 `
    "Create an orthographic scene where clicking a cube highlights it."
```

The `--constrained-plan` inference flag also works with `smollm2-eval-threejs`
and `smollm2-benchmark-threejs` with a positive `--thinking-budget`, one beam,
and one candidate. The grammar prevents arbitrary API names in the plan only.
An unfinished plan is discarded; the coding adapter still generates HTML
normally and can still invent APIs.

### Prefill the reasoning trace

Pass `--reasoning-prefix` to start the assistant response with exact text and
generate the continuation in the same response. Include any desired trailing
space or newline; no separator or `HTML:` marker is inserted.
If the model echoes the task after an inline `HTML:`, try anchoring the
continuation at the document itself. In PowerShell, set
`` $prefix = "Plan: Add lighting.`n`nHTML:`n<!doctype html>" ``
and pass `--reasoning-prefix $prefix`. The evaluator saves the raw text
separately from the extracted document.

```powershell
.\.venv\Scripts\python.exe -m smollm2_lora.reasoning chat `
    --coding-adapter outputs\noover-r32-9 `
    --reasoning-adapter outputs\noover-constrained-plan\reasoning `
    --reasoning-prefix "Plan: Use an orthographic camera. " `
    --max-new-tokens 2432 `
    "Create a scene where clicking a cube highlights it."
```

The prefix consumes context space but does not count toward `--max-new-tokens`.
It cannot be combined with `--thinking-budget` or constrained planning.
It also works in `smollm2-eval-threejs` and `smollm2-benchmark-threejs`;
the benchmark supplies the same prefix to both policies.

Pass `--threejs-html-prefix` to `smollm2-chat`, `smollm2-eval-threejs`,
`smollm2-benchmark-threejs`, `smollm2-eval-checkpoints`, or
`python -m smollm2_lora.reasoning chat` to always start inference with the
built-in Three.js HTML, HUD div, importmap, and module import prefix
(`<!doctype html><html lang="en">...import*as THREE from'three';`). It cannot
be combined with `--reasoning-prefix` or `--thinking-budget`.

`--supplemental-system` also works with those evaluation and benchmark commands;
the benchmark appends it to both policies' system prompts and records it in the
comparison and individual reports.
Assess the generated HTML in a browser and compare coding performance against
the untouched coding adapter. A short training loss or successful save alone
does not establish improved reasoning or preservation.

For development, evaluate the coding-only and stacked adapters using the same
system prompt and generation settings. `--reasoning-adapter` makes the
evaluator load both adapters and score the HTML after `HTML:`:

```powershell
$system = "You are a Three.js coding assistant. Give a brief solution plan under 'Plan:', then provide the complete standalone HTML under 'HTML:'."
python -m smollm2_lora.eval_threejs --adapter outputs\noover-r32-9 `
    --system $system --prompts data\threejs-dev-v1.txt `
    --output-dir outputs\reasoning-dev-baseline --num-beams 1 --num-candidates 1
python -m smollm2_lora.eval_threejs --adapter outputs\noover-r32-9 `
    --reasoning-adapter outputs\noover-reasoning-v2\reasoning `
    --system $system --prompts data\threejs-dev-v1.txt `
    --output-dir outputs\reasoning-dev-v2 --num-beams 1 --num-candidates 1
```

Only after choosing settings on development data, run the frozen benchmark
once, comparing the original coding adapter with its matching stacked adapter:

```powershell
python -m smollm2_lora.benchmark_threejs `
    --adapter outputs\noover-r32-9 `
    --reasoning-adapter outputs\noover-reasoning-v2\reasoning `
    --baseline-adapter outputs\noover-r32-9 `
    --output-dir outputs\reasoning-benchmark-v2
```

Both benchmark policies receive the same reasoning system instruction. Browser
scores are imperfect proxies for meeting every requested behavior; inspect
the development reports as well. Do not select or revise data using final
benchmark results.

Fresh adapters now default to LoRA rank 32 and alpha 64, doubling trainable
adapter capacity relative to the original rank-16 runs. Override these with
`--lora-rank` and `--lora-alpha`. LoRA dimensions are fixed by the saved matrix
shapes: an existing rank-16 adapter cannot be enlarged during
`--init-adapter` continuation. To test the larger adapter against forgetting,
train it fresh on the complete replay-mixed corpus:

```powershell
smollm2-train-verified-sft --data data/train-three.jsonl `
	--output-dir outputs/noover-r32-v1 `
	--quality-profile benchmark --min-browser-reward 0.7 `
	--lora-rank 32 --lora-alpha 64 `
	--epochs 3 --learning-rate 5e-5
```

To train a fresh adapter with an unquantized FP16 base instead of the default
4-bit base, use `--base-fp16`. This uses more GPU memory; reduce the batch size
if needed. The base weights remain frozen, and only the LoRA adapter is saved.

```powershell
smollm2-train-verified-sft --data data/train-three.jsonl `
	--output-dir outputs/train-three-quality-fp16 `
	--base-fp16 --quality-profile benchmark --min-browser-reward 0.7 `
	--lora-rank 32 --lora-alpha 64 `
	--epochs 3 --learning-rate 5e-5 --max-seq-length 2048 `
	--batch-size 1 --gradient-accumulation-steps 8
```

Increasing rank adds capacity but does not itself prevent forgetting. Keep the
replay examples in the training mixture and compare saved candidates on a
prompt-disjoint development set before using the final benchmark.

To penalize changes from the starting policy while learning new examples, pass
`--sft-kl-coef` to either SFT command. The default is `0`, which preserves the
existing cross-entropy-only behavior. A positive coefficient adds a token-level
KL penalty against the base model for fresh adapters, or against the starting
adapter when using `--init-adapter`. The option is SFT-only; it is not used for
DPO or GRPO. For example:

```powershell
smollm2-train-verified-sft --data data/train-three.jsonl `
	--init-adapter outputs/noover `
	--output-dir outputs/noover-kl-sft `
	--quality-profile benchmark --min-browser-reward 0.7 `
	--epochs 1 --learning-rate 1e-5 --sft-kl-coef 0.1
```

Increasing the coefficient strengthens the constraint on the starting policy.
Tune it by comparing the new adapter with its starting policy on both the new
task and held-out preservation prompts; it is not a substitute for representative
replay data.

### Syntax/runtime-verified SFT

Use the separate verified SFT command to execute every assistant target in
headless Chromium before allocating the model. Each target receives a binary
`error_loss`: zero when it has no JavaScript syntax or runtime errors, and one
otherwise. Only zero-loss targets are passed to SFT.

SFT still optimizes differentiable token cross-entropy; a browser pass/fail
result cannot itself supply gradients. The error loss is therefore a data
admission metric that prevents broken targets from contributing to the SFT
loss.

By default, verified SFT computes loss over every token in each conversation.
Pass `--completion-only-loss` to train only on the final assistant completion,
masking the system prompt and user request:

```powershell
smollm2-train-verified-sft --data data/train-three.jsonl `
	--output-dir outputs/train-three-verified-sft `
	--completion-only-loss
```

Install Chromium support and inspect the filtered corpus first:

```powershell
python -m pip install -e ".[dev,rlvr]"
python -m playwright install chromium
smollm2-train-verified-sft --data data/train-three.jsonl `
	--output-dir outputs/train-three-verified-sft --preflight-only
```

The command writes `verified_sft_train.jsonl` and `verified_sft_report.json`
inside the output directory. Review the reported failures, then train by
running the same command without `--preflight-only`:

```powershell
smollm2-train-verified-sft --data data/train-three.jsonl `
	--output-dir outputs/train-three-verified-sft
```

Use `--init-adapter` to continue an existing adapter. A separate output
directory is required so the source adapter is not overwritten.

Browser scores are cached in `verified_sft_score_cache.sqlite3` inside the
output directory. Re-running the preflight, including with a different
`--min-browser-reward`, reuses scores for unchanged prompts and completions;
the current quality profile and threshold are always applied to those scores.
Use `--score-cache` to share the cache across output directories. Scores are
invalidated when the browser scorer implementation, Playwright version, browser
timeouts, or input prompt/completion changes.

For benchmark-oriented continuation, use the `benchmark` quality profile. In
addition to rejecting syntax and runtime failures, it excludes incomplete
documents, browser errors, blank canvases, missing core rendering behavior,
partial prompt-requirement/quality checks, imperfect JavaScript structure, and
targets below the requested browser reward. The report includes rejection counts
for each reason, so inspect the preflight yield before training:

```powershell
smollm2-train-verified-sft --data data/train-three.jsonl `
	--output-dir outputs/noover-benchmark-sft-preflight `
	--quality-profile benchmark --min-browser-reward 0.7 --preflight-only
```

If the accepted corpus is large and diverse enough, continue from `noover` with
a low learning rate and one epoch. This keeps the known-good adapter intact and
limits catastrophic drift from repeatedly fitting a small filtered corpus:

```powershell
smollm2-train-verified-sft --data data/train-three.jsonl `
	--init-adapter outputs/noover `
	--output-dir outputs/noover-benchmark-sft-v1 `
	--quality-profile benchmark --min-browser-reward 0.7 `
	--epochs 1 --learning-rate 1e-5 `
	--completion-only-loss --max-seq-length 2048
```

The historical cleaning report records a 249-example version of
`data/train-three.jsonl`. The current file contains 337 examples. Twenty-four
examples using light-dependent materials now have hemisphere lighting, and
12 additional examples demonstrate lit and unlit materials. The added examples
come from the browser-tested v7 lighting dataset. Run a preflight on the full
current file before training; the historical report does not verify this version.
Use `--max-seq-length 2048` to accommodate the longer examples.

For full-window Three.js examples, call `renderer.setSize()` during setup
before the first frame, and update the camera projection and renderer size
when the viewport changes. If you pass `false` to leave styling to CSS,
give the canvas explicit viewport-sized CSS dimensions so high-DPI drawing
buffers don't enlarge its layout.

For code-generation continuation, add `--completion-only-loss` so the loss is
focused on assistant targets. Before training again, compare the previous
run's saved checkpoints against its starting adapter on the separate
development prompts. This can recover an earlier, less-overfit checkpoint
instead of continuing from the last epoch:

```powershell
smollm2-eval-checkpoints --run-dir outputs/noover-r32-10 `
	--baseline-adapter outputs/noover-r32-9 `
	--prompts data/threejs-dev-v1.txt `
	--output-dir outputs/noover-r32-10-dev `
	--max-new-tokens 1572 --temperature 0 --num-beams 4 --num-candidates 1
```

Use the `recommended_adapter` from `comparison.json` as the next run's
`--init-adapter`; compare that run's checkpoints against the same baseline and
development prompts before using the frozen 24-task benchmark. The checkpoint
evaluator forwards beam and candidate counts explicitly so development results
can match the benchmark's decoding settings. If the preflight yield is too
small, add new general Three.js training tasks or improve their targets instead
of lowering gates until broken examples are admitted.

To select the strongest checkpoint from a long verified-SFT run, evaluate each
saved epoch against the starting adapter on the separate development prompts.
Then run the frozen benchmark once on the recommended adapter. Keep generation
settings identical to the benchmark (`1572` tokens, greedy decoding):

```powershell
.\.venv\Scripts\smollm2-train-verified-sft.exe `
	--data data/train-three.jsonl `
	--init-adapter outputs/noover `
	--output-dir outputs/noover-r32-15 `
	--quality-profile benchmark `
	--min-browser-reward 0.7 `
	--max-seq-length 2048 `
	--batch-size 2 `
	--gradient-accumulation-steps 2 `
	--epochs 30 `
	--learning-rate 5e-6

.\.venv\Scripts\smollm2-eval-checkpoints.exe `
	--run-dir outputs/noover-r32-15 `
	--baseline-adapter outputs/noover `
	--prompts data/threejs-dev-v1.txt `
	--output-dir outputs/noover-r32-15-dev `
	--max-new-tokens 1572 --temperature 0 --num-beams 1 --num-candidates 1

$selection = Get-Content outputs/noover-r32-15-dev/comparison.json -Raw |
	ConvertFrom-Json
.\.venv\Scripts\smollm2-benchmark-threejs.exe `
	--adapter $selection.recommended_adapter `
	--output-dir outputs/noover-r32-15-benchmark
```

The development comparison can recommend the starting adapter if no saved
checkpoint improves its ranking. This preserves the frozen benchmark as a final
measurement rather than using it to choose among 30 epochs.

### Fresh-base Three.js SFT

For a clean experiment that does **not** initialize from `noover` or any other
adapter, assemble a deduplicated prompt/completion mixture, exclude the current
development and benchmark prompts, and measure exact SmolLM2 chat-template
lengths. Then browser-filter the candidates and standardize the accepted system
message. The checked-in candidate audit currently contains 414 records; 213
passed the strict Chromium benchmark profile, with no syntax/runtime failures.
The final dataset contains only those 213 complete browser-admitted HTML targets.

```powershell
python data\prepare_threejs_base_sft.py
smollm2-train-verified-sft --data data\threejs-base-sft-candidates-v1.jsonl `
	--output-dir outputs\threejs-base-sft-preflight-v1 `
	--quality-profile benchmark --min-browser-reward 0.7 `
	--max-seq-length 2048 --preflight-only
python data\finalize_threejs_base_sft.py
```

Train a **new LoRA adapter on the stock base model** (intentionally no
`--init-adapter`). With 213 admitted records and effective batch size 8, 40
optimizer steps are about 1.5 passes over the corpus; use checkpoints and dev
results rather than extending training to dozens of epochs:

```powershell
smollm2-train-verified-sft --data data\threejs-base-sft-v1.jsonl `
	--model-id HuggingFaceTB/SmolLM2-1.7B-Instruct `
	--output-dir outputs\threejs-base-sft-v1 `
	--quality-profile benchmark --min-browser-reward 0.7 `
	--max-seq-length 2048 --batch-size 1 `
	--gradient-accumulation-steps 8 --max-steps 40 `
	--learning-rate 2e-5 --seed 42
```

Score the fresh candidate on the separate 16-task development prompts first.
Keep decoding settings fixed for comparisons, and do not use these dev prompts
for training. Run the repeatedly used 24-task suite only as a final measurement;
15/24 passes is a goal, not a result this recipe can guarantee.

```powershell
smollm2-eval-threejs --adapter outputs\threejs-base-sft-v1 `
	--prompts data\threejs-dev-v1.txt `
	--output-dir outputs\threejs-base-sft-v1-dev `
	--max-new-tokens 1572 --temperature 0 --num-beams 1 --num-candidates 1
```

Run DPO with a preference JSONL containing `prompt`, `chosen`, and `rejected`
fields. Each field may use TRL's conversational message-list format. An existing
adapter is loaded trainably when `--init-adapter` is supplied. DPO also loads a
frozen copy of that adapter as its reference policy, so optimization measures
preference changes relative to the initial adapter rather than the base model:

### Safer DPO workflow

DPO learns the supplied preference ordering; it does not automatically improve
coding capability. Keep the original SFT adapter, improve the preference labels,
and compare checkpoints rather than assuming the last update is the best one.

Generate preferences from the **same SFT adapter** you intend to refine:

```powershell
smollm2-generate-dpo --adapter outputs/noover `
	--data data/train-three.jsonl `
	--output data/threejs-preferences-strict.jsonl `
	--num-generations 6 --temperature 0.6 --max-new-tokens 1568
```

Chosen answers now require complete documents, perfect JavaScript correctness,
full visual/requirement/quality scores, and no browser errors or missing core
behavior. A high aggregate score alone is not sufficient. Among eligible answers,
the generator chooses the best and pairs it with the closest rejection at least
`--min-score-margin 0.1` below it. Margins must be positive; duplicate answers and
ties do not form pairs. Each selected pair is checked twice by default
(`--verification-runs 2`), and an inconsistent preference is discarded.

These checks use the benchmark's general quality criteria, **not its task prompts
or reference answers**. They remain heuristics: changing pixels does not prove a
game mechanic works. Inspect accepted examples, add task-specific functional
tests when available, and monitor selection yield and task diversity. Do not
compensate for a low yield by accepting broken chosen answers.

To reuse existing preferences without loading a model or generating again:

```powershell
smollm2-generate-dpo --rescore-data data/threejs-preferences3.jsonl `
	--output data/threejs-preferences3-strict.jsonl
```

Re-scoring requires Playwright/Chromium and network access for Three.js imports,
but no GPU. It can swap the ordering if current checks disagree with the old
labels. It cannot recover candidates discarded during original generation.
Use `--limit 2` for a smoke run. Source, output, and report must be different files.
Reports default to `<output-stem>-report.json` beside the output; use `--report`
to override. They include input/output SHA-256 hashes, quality rejection counts,
selection yield, scores, repeated checks, and skip reasons. Existing output or
report files require explicit `--overwrite`.

Check token lengths **before** allocating GPU memory:

```powershell
smollm2-train --dpo --dpo-preflight-only `
	--data data/threejs-preferences3-strict.jsonl `
	--init-adapter outputs/noover --output-dir outputs/noover-dpo-strict `
	--max-seq-length 2048 --max-prompt-length 256
```

Preflight uses TRL's actual chat template/tokenization, including completion EOS.
It rejects any prompt or full pair exceeding the configured limits instead of
silently truncating. TRL 0.15.2's `keep_end` slicing can otherwise erase an entire
short answer when its partner is long. The audit gives required token limits and
warns about incomplete legacy chosen HTML. Reduce memory with smaller batches or
shorter **complete regenerated answers**, not truncated preference pairs.

Train a new adapter, never overwrite the original SFT adapter:

```powershell
smollm2-train --dpo --data data/threejs-preferences3-strict.jsonl `
	--init-adapter outputs/noover --output-dir outputs/noover-dpo-strict `
	--epochs 1 --max-seq-length 2048 --max-prompt-length 256 `
	--dpo-learning-rate 5e-7 --dpo-beta 0.1 --dpo-rpo-alpha 0.2 `
	--batch-size 1 --gradient-accumulation-steps 4 `
	--dpo-eval-fraction 0.1 --dpo-save-steps 10
```

New DPO defaults are one epoch, 2,048 total tokens, 256 prompt tokens, and
`--dpo-rpo-alpha 0.2`. RPO adds a chosen-answer negative-log-likelihood term to
DPO, helping retain good outputs instead of improving the preference margin
only by suppressing rejections. It is supported by the pinned TRL 0.15.2. This
coefficient is a conservative starting experiment, not a proven optimum; use
`--dpo-rpo-alpha 0` for a pure-DPO ablation.

Ten percent of unique preference prompts are reserved for validation by default.
Repeated tasks stay together even if case, whitespace, or system messages differ.
`--dpo-eval-data` accepts a separate, prompt-disjoint preference JSONL instead.
For tiny smoke tests only, disable validation with `--dpo-eval-fraction 0`.
This is a holdout from DPO updates, not necessarily from the earlier SFT corpus.

Checkpoints are saved and evaluated every ten optimizer steps, even within one
epoch. All checkpoints are retained for browser comparison (plan disk space
accordingly). With validation enabled, the best observed preference-validation
loss checkpoint is reloaded before final export. An initial SFT-policy validation
evaluation, final metrics, and selection details are recorded in
`dpo_run_report.json`; input lengths, hashes, and split counts are in
`dpo_data_audit.json`. **Preference loss is only a surrogate**, not proof of
better browser behavior. Very short runs may finish before their first checkpoint.

Use `smollm2-eval-checkpoints` with `--baseline-adapter outputs/noover`, the new
`--run-dir`, a fresh `--output-dir`, `--max-new-tokens 1572`, and `--prompts`
pointing to a separate development prompt list. It can now recommend **baseline**
when all DPO checkpoints are worse or tied. It ranks pass rate, fewer syntax and
runtime errors, JavaScript reward, then browser reward. Evaluate the selected
adapter on the project's final 24-task benchmark only after choosing settings;
do not use those benchmark prompts to generate preferences or repeatedly select
checkpoints. Keep decoding and browser settings identical to the SFT comparison.

`--dpo` and `--rlvr-browser` are mutually exclusive. SFT and GRPO sequence/epoch
defaults remain unchanged.

### Qwen teacher Ralph loop

Run a bounded, resumable teacher-distillation loop against the `noover` SFT
adapter. The command starts the requested llama.cpp Qwen server, generates fresh
answers for shuffled training prompts, keeps only answers that pass the strict
browser quality gate, and then stops the server before training so the teacher
and student do not compete for VRAM. A candidate adapter is retained only when it
improves the development ranking; otherwise the loop rolls back to the current
best adapter.

```powershell
smollm2-ralph `
	--baseline-adapter outputs/noover `
	--work-dir outputs/ralph-qwen38-noover `
	--target-pass-rate 0.26 `
	--max-iterations 5
```

The defaults launch this exact server configuration internally:

```powershell
llama serve `
	-hf unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL `
	-c 32768 `
	-ngl 999 `
	--port 8080
```

Use `--dry-run` to validate paths and print the server command without loading a
model. Each iteration writes its teacher data, browser report, adapter, and
development report below the work directory. `state.json` records the promoted
adapter and allows the same command to resume after interruption. By default the
loop uses the built-in development prompts for selection and runs the frozen
24-task benchmark once at the end. This avoids repeatedly tuning against the
final benchmark. Pass `--dev-prompts path/to/prompts.txt` for a private selection
set or `--skip-final-benchmark` while exploring settings.

The default target is `0.26`, not `0.25`, because the requested result is
strictly above 25%. The loop cannot guarantee that result; it preserves the
baseline when an experiment regresses and records the final measured benchmark
rate in `state.json`.

## Generate chat completions

```powershell
smollm2-chat "My order AC-1042 arrived with a cracked mug. What should I do?"
```

### Edit one HTML file

Use the bounded edit harness to let an adapter inspect and change one file. The
model can only run `GREP`, apply an exact `EDIT_CODE` search/replace, or finish
with `DONE`; it cannot choose another path or execute shell commands. `GREP`
returns each match with 15 lines before and after it.

```powershell
smollm2-edit `
	--adapter outputs/noover-r32-v1 `
	--file index.html `
	--max-new-tokens 768 `
	"Make the scene background lighter and add a reset button"
```

The harness asks for one command per model turn and allows ten turns by default.
Use `--max-steps` to change that bound. For a merged model, replace `--adapter`
with `--model-path`. The model-facing command format is intentionally small:

```text
GREP renderer.setClearColor

EDIT_CODE
<SEARCH>
renderer.setClearColor(0x111111);
</SEARCH>
<REPLACE>
renderer.setClearColor(0xddeeff);
</REPLACE>

DONE
```

The protocol-specific dataset is `data/code-harness_train.jsonl`. Its 25
multi-turn trajectories cover HTML, CSS, and Three.js edits, multiple edits,
missing grep results, and ambiguous search recovery. Continue the existing
adapter at a low learning rate so it learns the command grammar without heavily
overwriting its Three.js behavior:

```powershell
smollm2-train `
	--data data/code-harness_train.jsonl `
	--init-adapter outputs/noover-r32-v1 `
	--output-dir outputs/noover-r32-edit-v1 `
	--epochs 3 --learning-rate 1e-5 `
	--max-seq-length 2048 --batch-size 1 `
	--gradient-accumulation-steps 4
```

Compare deterministic completions from the untouched base model and the LoRA
adapter. Models are loaded sequentially to keep GPU usage low:

```powershell
smollm2-validate
Get-Content outputs\validation.md
```

The adapter works when the LoRA completions differ from the base and reliably
follow the learned two-line format. This qualitative check verifies loading and
generation; a held-out dataset and task-specific metrics are still needed to
measure model quality.

## Browser-verified RLVR

The training CLI has an opt-in GRPO mode that generates groups of completions
and scores each one in headless Chromium. Normal `smollm2-train` SFT behavior is
unchanged unless `--rlvr-browser` is supplied.

Browser GRPO is experimental. Use fixed held-out browser tests and keep the
original SFT adapter. A rising training reward does not prove better JavaScript,
especially when most candidate groups have zero reward variance. Do not continue
training an RLVR adapter that emits more runtime errors or out-of-distribution
characters.

To recover from a degraded RLVR run, train a fresh adapter from the verified
source data rather than continuing from the RLVR checkpoint:

```powershell
smollm2-train --data data/train-three.jsonl `
	--output-dir outputs/train-three-sft-clean `
	--max-seq-length 1536 --batch-size 2 `
	--gradient-accumulation-steps 4 --epochs 5 --learning-rate 5e-5
```

The trusted `train-three.jsonl` corpus is ASCII-only. Suppress non-ASCII tokens
when generating Three.js code if an experimental adapter has drifted:

```powershell
smollm2-chat --adapter outputs/train-three-sft-clean --ascii-only `
	--max-new-tokens 1536 "Create a standalone Three.js example."
```

Install the optional dependency and its browser once:

```powershell
python -m pip install -e ".[dev,rlvr]"
python -m playwright install chromium
```

Check the reward components for an existing example before training:

```powershell
smollm2-score-browser data/threejs-mini-games/005-dungeon-loot/index.html `
	--prompt "Create a standalone interactive Three.js dungeon loot mini-game."
```

Run a one-step RLVR smoke test on a Three.js conversation dataset:

```powershell
smollm2-train --rlvr-browser --data data/threejs-mini-games_train.jsonl `
	--init-adapter outputs/train-three-lora-overfit2 `
	--output-dir outputs/threejs-js-rlvr-smoke --max-steps 1 `
	--batch-size 4 --gradient-accumulation-steps 1 --num-generations 4 `
	--max-completion-length 128
```

For useful Three.js quality, first train with SFT and then let GRPO refine that
adapter. Starting GRPO from the base model wastes most early samples on invalid
or incomplete HTML. This conservative RTX 3090 run limits policy drift and
should finish comfortably within one day:

```powershell
smollm2-train --rlvr-browser --data data/train-three.jsonl `
	--init-adapter outputs/train-three-lora-overfit2 `
	--output-dir outputs/train-three-js-rlvr `
	--max-steps 64 --batch-size 4 --gradient-accumulation-steps 1 `
	--num-generations 4 --max-prompt-length 128 `
	--max-completion-length 1024 --rlvr-learning-rate 1e-7 `
	--rlvr-beta 0 --javascript-reward-weight 0.8 `
	--quality-reward-weight 0.2
```

Start from the known-good SFT adapter, not an adapter from a previous degraded
RLVR run. Four candidates improve the chance that each GRPO group contains both
valid and invalid JavaScript. The lower learning rate and 64-step limit reduce
drift away from the SFT policy.
The run retains each 16-step checkpoint so held-out browser tests can select the
best checkpoint instead of assuming the final one is best.

Keep `--rlvr-beta 0` when using `--init-adapter`. With TRL 0.15.2, PEFT KL is
computed against the adapter-disabled base model rather than the initial SFT
adapter, so a positive beta pulls the policy away from SFT behavior. The CLI
prints a warning when these options are combined.

The defaults use the same 64-step, 1,024-completion-token budget when
`--max-steps` and `--max-completion-length` are omitted. The 1,024-token cap
covers about 95% of the verified answer lengths in `train-three.jsonl`. Use
`--gradient-accumulation-steps 1` for fastest feedback. Raising it multiplies
candidate generation and browser work per logged optimizer step.

In RLVR mode, `--max-seq-length` and `--learning-rate` are SFT-only options.
Use `--max-prompt-length`, `--max-completion-length`, and
`--rlvr-learning-rate` instead. `--rlvr-max-steps` defaults to 64 when a
positive `--max-steps` is not supplied, so a large `--epochs` value cannot
accidentally turn GRPO into a multi-week run.

The primary `javascript_reward` is progressive and contributes 80% of the
objective, but any detected syntax failure receives exactly zero. Valid
candidates independently earn credit for a complete document,
ASCII JavaScript, a resolvable Three.js import, valid syntax, a clean browser
runtime, and creation of a scene, camera, and renderer-backed canvas. Empty
output receives no reward: syntax, runtime, and ASCII credit require an actual
script. A complete candidate earns one only when all checks pass.
The scorer waits for two animation frames immediately after page load, then
exercises common pointer and keyboard handlers. Syntax failures, unresolved
Three.js imports, early animation-loop exceptions, and interaction-time errors
therefore lose their corresponding credit while retaining useful signal from
the milestones that did pass.
The remaining 20% is the shaped visual, behavior, requirement, compatibility,
and quality reward. Canvas color diversity is graded rather than binary, giving
GRPO more resolution when several candidates render successfully. Both rewards
share one Chromium evaluation. Browser checks
remain heuristic: passing them is useful evidence, not proof that every
requested game mechanic is correct.

## Evaluate a fine-tuned Three.js model

Compare the untouched SmolLM2 base model and a fine-tuned adapter on the bundled
24-task held-out coding benchmark. Each completion is checked for JavaScript
syntax, browser runtime errors, visible rendering, interaction, prompt coverage,
Three.js compatibility, and standalone-document quality in Chromium:

```powershell
smollm2-benchmark-threejs --adapter outputs/long2-dpo-v2 `
	--output-dir outputs/benchmark-long2-dpo-v2
```

For an adapter trained on an unquantized FP16 base, evaluate both policies
with FP16 base weights as well:

```powershell
.\.venv\Scripts\smollm2-benchmark-threejs.exe `
    --adapter outputs\train-three-quality-fp16 `
    --output-dir outputs\benchmark-train-three-quality-fp16-full `
    --base-fp16
```

`--base-fp16` uses more GPU memory and applies to both the adapter and the
baseline. Without it, the base remains 4-bit; `--fp16` alone only changes the
4-bit model's compute dtype. The same `--base-fp16` option is available for
`smollm2-eval-threejs`.

The models are loaded in separate processes to limit GPU memory use. The default
is deterministic one-shot generation (`--num-beams 1 --num-candidates 1`) so both
models receive the same budget. Pass `--temperature 0.7` (default `0.0`, greedy)
to sample instead; the value is forwarded to both models and recorded under
`generation` in `comparison.json`. The command writes `comparison.json`, individual
model reports, generated HTML, and a frozen copy of the prompts under the output
directory. The comparison includes paired wins, pass and error rates, mean browser
rewards, deltas, and category-level results. Supply a compatible JSON task suite
with `--suite` to benchmark on private prompts; keep benchmark tasks out of training
data to avoid contamination.

Use `--repetition-penalty 0.95` to try a small reduction from the standard
benchmark default of `1.0`. Values below `1` encourage repetition, so watch for
loops or duplicated code; values above `1` discourage it. The option applies
to both compared models and is recorded in their reports and `comparison.json`.
With `--thinking-budget`, an explicit value applies to both the planning and
answer stages; without it those stages retain the model's generation defaults.
In that case their report records `null` for the inherited value.

### Low-temperature beam sampling

Use `--low-temperature-beam-sampling --num-candidates 1` with
`smollm2-benchmark-threejs` to compare both models using four sampled beams at
temperature `0.1`, rather than the deterministic default. The preset is also
available in `smollm2-eval-threejs`, `smollm2-eval-checkpoints`, and
`smollm2-chat`. Candidate counts retain each command's existing default;
set one explicitly to match the four-beam, single-result baseline. The
benchmark and evaluator record the preset and effective settings in their reports.
Sampling is stochastic, so results can vary between runs.

The preset cannot be combined with `--temperature` or a beam count other than
four. It also cannot be combined with deterministic-only decoding strategies,
including beam patience, verifier guidance, lookahead, and adaptive branching,
or with a different reasoning temperature. The preset accepts one to four
candidates. Without the flag, existing settings
are unchanged. For other temperatures, use `--temperature` and `--num-beams`
directly.

### LoRA inference strength

Use `--lora-strength 0.5` with `smollm2-chat`, `smollm2-eval-threejs`, or
`smollm2-benchmark-threejs` to halve the unmerged coding LoRA contribution.
The default `1.0` preserves the trained strength; `0` removes the LoRA
contribution and values above `1` amplify it. In benchmarks this applies only
to the fine-tuned side, not the baseline, and is recorded in the reports.
For stacked adapters it changes the coding adapter only. Merged models cannot
be rescaled; non-default strengths require a LoRA without DoRA, trained bias,
or `modules_to_save`.

### Experimental decoder looping

Compare `noover-r32-9` with and without replaying part of its decoder:

```powershell
.\.venv\Scripts\smollm2-benchmark-threejs.exe `
    --adapter outputs\noover-r32-9 `
    --baseline-adapter outputs\noover-r32-9 `
    --loop-passes 2 --base-fp16 `
    --output-dir outputs\benchmark-noover-r32-9-loop2
```

`--loop-passes 2` runs the middle four layers twice on the fine-tune side
only. On SmolLM2-1.7B this replays layers 10 through 13 (zero-based).
Use `--loop-layers START END` to select a different half-open range, or omit
the loop flags for ordinary inference. The same `--loop-passes` and
`--loop-layers` flags also work in `smollm2-eval-threejs` and
`smollm2-train-verified-sft`. During verified SFT training, replaying layers
keeps the canonical 24-layer module structure intact so saved LoRA adapters
remain compatible with standard or looped inference. Replays share the loaded
weights, including LoRA, and during inference use separate KV-cache slots.
Additional passes cost compute and cache memory; better scores are
not guaranteed. `comparison.json` records the loop settings and generation
time for each side, excluding browser scoring.

### Experimental adapter-contrastive decoding

Use `--adapter-contrastive` to favor tokens that the LoRA adapter scores
higher than the adapter-disabled model does. Among allowed tokens with at
least 10% of the adapter's top probability, decoding picks the highest
`adapter logit - 0.5 * base logit`. This shares model weights but uses a
second forward pass and KV cache. Quality gains are not guaranteed.

```powershell
.\.venv\Scripts\python.exe -m smollm2_lora.benchmark_threejs `
    --adapter outputs\noover-r32-9 `
    --baseline-adapter outputs\noover-r32-9 `
    --adapter-contrastive --num-beams 1 --num-candidates 1 --temperature 0 `
    --max-new-tokens 2432 --output-dir outputs\r329-contrastive
```

The benchmark applies the flag only to the fine-tune side. The standalone
`smollm2-eval-threejs` command also supports it; set both beams and candidates
to `1`. It requires greedy decoding with a single unmerged LoRA adapter.

### Experimental multi-token lookahead

Use `--multi-token-lookahead` to rerank uncertain greedy tokens. When the entropy
of the allowed next-token distribution is at least 0.8 nats, it samples up to
8 future tokens at temperature 0.1 for each of the top 3 candidates. It selects
the largest `candidate log probability + 0.5 * mean future log probability`.
Rollouts stop at EOS or the remaining generation budget; an immediate EOS has
zero future score. This is a probability-based heuristic, not a code verifier
or an implementation of Phi-Decoding, and quality gains are not guaranteed.
The sampled rollouts use PyTorch's random generator and require extra compute
and KV-cache memory. Repetition, n-gram and ASCII restrictions apply to rollouts.

```powershell
.\.venv\Scripts\python.exe -m smollm2_lora.benchmark_threejs `
    --adapter outputs\noover-r32-9 --baseline-adapter outputs\noover-r32-9 `
    --multi-token-lookahead --num-beams 1 --num-candidates 1 --temperature 0 `
    --max-new-tokens 2432 --output-dir outputs\r329-lookahead
```

Only the fine-tuned benchmark side uses lookahead; the setting is recorded in
the reports. `smollm2-eval-threejs` and `smollm2-chat` also support the flag.
Use one beam and one candidate with temperature zero. It cannot be combined
with separate reasoning sampling, adapter contrastive decoding, verifier
guidance, or a thinking budget. Rollouts require a causal model supporting
`num_logits_to_keep`, as the project's SmolLM2/Llama models do.

### Experimental entropy-guided adaptive branching

Use `--entropy-adaptive-branching` for an EDEN-inspired heuristic, not the
original EDEN algorithm. At each step, the entropy in nats of the best live
beam's allowed next-token distribution determines the global search width:
below 0.3: 1; 0.3 to below 0.8: 2; 0.8 through 1.5: 4; above 1.5: 8.
Candidates from all live beams are ranked by cumulative log probability and
pruned to that width. EOS candidates are saved separately; the final result
maximizes mean generated-token log probability, including EOS when present.
Repetition penalty, n-gram blocking, and ASCII suppression apply before entropy
and scoring. The custom loop uses a KV cache and requires a causal model
supporting `num_logits_to_keep`. Other generation-config decoding processors
are not applied. Adaptive search can cost more memory and computation than
greedy decoding; benchmark and calibrate the thresholds before relying on it.
Quality improvements are not guaranteed.

```powershell
.\.venv\Scripts\python.exe -m smollm2_lora.benchmark_threejs `
    --adapter outputs\noover-r32-9 --baseline-adapter outputs\noover-r32-9 `
    --entropy-adaptive-branching --num-beams 1 --num-candidates 1 --temperature 0 `
    --max-new-tokens 2432 --output-dir outputs\r329-adaptive
```

Only the fine-tuned benchmark side uses adaptive branching; reports record the
setting and generation time. The flag also works with `smollm2-eval-threejs`
and `smollm2-chat`. It requires temperature zero, one beam and one candidate,
and cannot be combined with lookahead, adapter contrastive decoding, verifier
guidance, an explicit length penalty, or a thinking budget.

### Canonical beam-search stopping

Pass `--beam-early-stopping-never --num-beams 4` to `smollm2-chat`,
`smollm2-eval-threejs`, or `smollm2-benchmark-threejs` to use Transformers'
canonical beam-search stopping (`early_stopping="never"`): search stops when
no better candidate can be found, or at the token limit. Without the flag the
model's default stopping behavior is unchanged. The flag requires at least two
beams and cannot be combined with `--beam-patience`. The benchmark applies it
to both policies and records it in reports. Verifier-guided search already
uses this stopping mode.

### Beam search with patience

Pass `--beam-patience 1.5 --num-beams 4 --temperature 0` to
`smollm2-eval-threejs`, `smollm2-benchmark-threejs`, or `smollm2-chat` to
keep four active beams while collecting up to six completed hypotheses.
The target is `ceil(num_beams * patience)`; patience must be finite and at
least 1. Search stops when that target is reached or the token limit is
reached, and returns the requested number of highest-scoring candidates
(including unfinished beams if the token limit is reached). Length penalty
still controls their ranking. This opt-in uses completed-count stopping,
including for patience 1, rather than the default Transformers heuristic.
It requires deterministic beam search with at least two beams and cannot be
combined with the other experimental decoding strategies or a thinking budget.
The benchmark applies the setting to both policies and records it in reports.
This follows the patience idea in [Kasai et al.](https://aclanthology.org/2024.lrec-main.7/).

### Experimental verifier-guided beam search

```powershell
.\.venv\Scripts\python.exe -m smollm2_lora.benchmark_threejs `
    --adapter outputs\noover-r32-9 --baseline-adapter outputs\noover-r32-9 `
    --verifier-guided-beam-search 2 --temperature 0 --num-beams 4 --num-candidates 1 `
    --max-new-tokens 2432 --output-dir outputs\r329-verifier-beam
```

The verifier changes which partial beams survive, not just the final ranking.
It gives small bonuses for HTML/script milestones, then uses Chromium's
JavaScript correctness reward once a page closes. The score is cumulative
model log-probability plus `WEIGHT * verifier_score`; the default weight is
`2.0` when the flag is passed without a value. Search uses a per-beam
shortlist, so it does not guarantee the global optimum.

The benchmark guides only the fine-tune side and uses `--length-penalty 0`
on both sides to match the raw log-probability objective. Use the same adapter
on both sides to isolate the change. Browser checks performed during search
count toward `generation_seconds`. The standalone `smollm2-eval-threejs` also
supports the flag; pass `--num-candidates 1` explicitly.

Use `--supplemental-user "Additional instruction"` to append guidance to each
user prompt for both policies. The system instruction is unchanged, and browser
scoring still uses the original benchmark task. The supplement is recorded in
`comparison.json` and the individual model reports; `prompts.txt` remains the
original task list. The flag is also available with `smollm2-eval-threejs`.

Add `--verifier-threejs-structure` alongside `--verifier-guided-beam-search`
to try an alternative verifier. It gives up to 0.5 points for six textual
signals after the first HTML script tag: a scene, camera, renderer, mesh,
animation loop, and resize handler. On a completed page it adds half the
Chromium JavaScript correctness reward, for a maximum of 1. The cumulative
beam objective and weight are unchanged. These are simple text matches, not
proof that code works or meets the prompt, and can reward comments or strings;
quality improvements are not guaranteed. The benchmark enables this score
only for the fine-tuned policy and records the flag in its reports.

### Robust benchmark scoring

Pass `--robust-scoring` to `smollm2-benchmark-threejs`, `smollm2-eval-threejs`,
or `python -m smollm2_lora.browser_reward` to enable a stricter, better-calibrated
browser scoring system for both evaluated policies:

```powershell
.\.venv\Scripts\python.exe -m smollm2_lora.benchmark_threejs `
    --adapter outputs\noover-r32-9 `
    --robust-scoring `
    --output-dir outputs\r329-robust
```

Compared to the default legacy scorer, `--robust-scoring`:

- Evaluates visual composition from quantized color buckets (filtering
  anti-aliasing noise), foreground coverage, edge density, spatial cell
  occupancy, and viewport coverage instead of raw unique RGBA counts.
- Separates passive canvas animation from interactive input response (requiring
  real JS input handlers alongside canvas/HUD changes) and tests live viewport
  resizing in Chromium.
- Checks prompt-specific Three.js requirements against comment-stripped
  `<script>` code (including named imports, custom renderer variable names,
  `window.onresize`, multi-object creation, and task-specific APIs) instead of
  coarse whole-HTML regexes.
- Filters benign headless errors (such as `favicon.ico` and pointer-lock
  rejections), differentiates early load crashes from interaction-only errors,
  and replaces brittle `== 1.0` pass cliffs with calibrated thresholds that
  require actual animation/behavior.

Each sample in `report.json` includes a `details` object with the visual
metrics, animation/interaction/resize flags, and matched/missed requirements.

Run the adapter against eight held-out, compositional mini-game prompts and
check each completion in Chromium:

```powershell
smollm2-eval-threejs --adapter outputs/train-three-lora-overfit-long
```

The command writes `outputs/threejs-eval/report.json`, plus the raw completion
and extracted HTML for every prompt. It reports syntax and runtime error rates,
complete-document, valid-import, scene, camera, renderer, and visible-canvas
rates, mean rewards, and a strict pass rate. A strict pass requires error-free
JavaScript, complete standalone HTML, a visible Three.js canvas, all statically
detectable prompt requirements, an animation loop, resize handling, and no
placeholder code.

Use thresholds to make regressions fail with a nonzero exit code:

```powershell
smollm2-eval-threejs --adapter outputs/train-three-lora-overfit-long `
	--min-pass-rate 0.75 --max-syntax-error-rate 0
```

Evaluate every saved GRPO checkpoint and the final adapter against the same SFT
baseline, prompts, and generation settings:

```powershell
python -m smollm2_lora.eval_checkpoints `
	--run-dir outputs/train-three-js-rlvr `
	--baseline-adapter outputs/train-three-lora-overfit2 `
	--output-dir outputs/train-three-js-rlvr-comparison
```

The command writes one normal evaluation report per adapter and a top-level
`comparison.json` containing metric deltas from the SFT baseline. It selects the
best checkpoint by pass rate, then syntax error rate, then browser reward. Use
`--prompts` for a private held-out prompt file and `--include-steered-prompts`
to run all built-in cases.

Supply a UTF-8 file with one prompt per line using `--prompts` to maintain a
private held-out set. Avoid evaluating on prompts copied from the training data.

## Data format

Each line in `data/train.jsonl` is one conversation:

```json
{"messages":[{"role":"system","content":"..."},{"role":"user","content":"..."},{"role":"assistant","content":"..."}]}
```