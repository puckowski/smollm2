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

Continue SFT from an existing LoRA adapter with `--init-adapter`. Use a new
output directory so the source adapter remains available for comparison:

```powershell
smollm2-train --data data/train-three.jsonl `
	--init-adapter outputs/train-three-lora `
	--output-dir outputs/train-three-lora-continued `
	--epochs 1 --learning-rate 5e-5
```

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

Increasing rank adds capacity but does not itself prevent forgetting. Keep the
replay examples in the training mixture and compare saved candidates on a
prompt-disjoint development set before using the final benchmark.

### Syntax/runtime-verified SFT

Use the separate verified SFT command to execute every assistant target in
headless Chromium before allocating the model. Each target receives a binary
`error_loss`: zero when it has no JavaScript syntax or runtime errors, and one
otherwise. Only zero-loss targets are passed to SFT.

SFT still optimizes differentiable token cross-entropy; a browser pass/fail
result cannot itself supply gradients. The error loss is therefore a data
admission metric that prevents broken targets from contributing to the SFT
loss.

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
	--epochs 1 --learning-rate 1e-5
```

Select this candidate on a prompt-disjoint development set before running the
frozen 24-task benchmark. If the preflight yield is too small, add new general
Three.js training tasks or improve their targets instead of lowering gates until
broken examples are admitted.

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

The models are loaded in separate processes to limit GPU memory use. The default
is deterministic one-shot generation (`--num-beams 1 --num-candidates 1`) so both
models receive the same budget. The command writes `comparison.json`, individual
model reports, generated HTML, and a frozen copy of the prompts under the output
directory. The comparison includes paired wins, pass and error rates, mean browser
rewards, deltas, and category-level results. Supply a compatible JSON task suite
with `--suite` to benchmark on private prompts; keep benchmark tasks out of training
data to avoid contamination.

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