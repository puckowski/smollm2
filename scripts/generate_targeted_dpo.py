"""Generate on-policy + skill-targeted DPO preference pairs from outputs/noover-r32-9."""

from __future__ import annotations

import json
from pathlib import Path

from transformers import set_seed

from smollm2_lora.browser_reward import BrowserRewardScorer, javascript_correctness_reward
from smollm2_lora.eval_threejs import sample_passes
from smollm2_lora.modeling import complete_chat_candidates, load_model_with_adapter, load_tokenizer


def _rank_key(res):
    js = javascript_correctness_reward(res)
    return (
        int(sample_passes(res)),
        int(not res.syntax_failure),
        int(not res.runtime_exception),
        js,
        res.reward,
        res.requirements,
        res.visual,
    )


def main() -> None:
    set_seed(42)
    root = Path(__file__).resolve().parents[1]
    adapter_path = root / "outputs/noover-r32-9"

    # Load benchmark prompts to guarantee zero leakage
    bench = json.loads((root / "src/smollm2_lora/threejs_benchmark.json").read_text(encoding="utf-8"))
    bench_prompts = {t["prompt"].strip().lower() for t in bench["tasks"]}

    # Load 13 key weak-skill corrections + 13 distinct skill families from additions_v2 (all Chromium-verified)
    corr_all = [
        json.loads(line)
        for line in (root / "data/train-three-r32-v59-b4-corrections.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    adds_all = [
        json.loads(line)
        for line in (root / "data/verified_sft_additions_v2.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    corr_indices = [1, 4, 5, 7, 10, 11, 13, 14, 15, 17, 19, 20, 21, 22]
    adds_indices = [0, 3, 6, 9, 12, 15, 18, 20, 23, 26, 28, 30, 32]
    selected_recs = [corr_all[i] for i in corr_indices] + [adds_all[i] for i in adds_indices]

    records: list[dict] = []
    seen_prompts: set[str] = set()
    for rec in selected_recs:
        user_prompt = rec["messages"][-2]["content"].strip()
        key = user_prompt.lower()
        if key in bench_prompts or key in seen_prompts:
            continue
        seen_prompts.add(key)
        records.append(rec)

    print(f"Generating on-policy candidates from {adapter_path} for {len(records)} prompts...", flush=True)
    tokenizer = load_tokenizer()
    model = load_model_with_adapter(adapter_path)
    scorer = BrowserRewardScorer(timeout_ms=8000, settle_ms=250)

    new_pairs: list[dict] = []
    on_policy_count = 0
    mixed_count = 0
    skipped_count = 0

    try:
        for idx, rec in enumerate(records, 1):
            prompt_msgs = rec["messages"][:-1]
            user_prompt = prompt_msgs[-1]["content"]
            gold_html = rec["messages"][-1]["content"]

            candidates = complete_chat_candidates(
                model,
                tokenizer,
                prompt_msgs,
                num_return_sequences=3,
                max_new_tokens=1400,
                temperature=0.55,
                ascii_only=True,
            )
            scored = [(c.strip(), scorer.score(c, user_prompt)) for c in candidates if c.strip()]
            if not scored:
                skipped_count += 1
                continue

            passing = [item for item in scored if sample_passes(item[1])]
            failing = [item for item in scored if not sample_passes(item[1])]

            if passing and failing:
                # 100% on-policy pair: best passing vs worst failing
                best_chosen = max(passing, key=lambda x: _rank_key(x[1]))
                worst_rejected = min(failing, key=lambda x: _rank_key(x[1]))
                chosen_text = best_chosen[0]
                rejected_text = worst_rejected[0]
                mode = "on-policy"
                on_policy_count += 1
            elif failing:
                # 0/4 passed on-policy: pair Chromium-verified gold with worst on-policy failure
                worst_rejected = min(failing, key=lambda x: _rank_key(x[1]))
                chosen_text = gold_html
                rejected_text = worst_rejected[0]
                mode = "gold+rej"
                mixed_count += 1
            else:
                # All 4 passed! Skip (model already aces this prompt)
                skipped_count += 1
                print(f"[{idx:02d}/{len(records)}] SKIP (4/4 pass) | {user_prompt[:60]}", flush=True)
                continue

            # Ensure sequence stays within 2048 tokens for DPO preflight (no truncation!)
            c_len = len(tokenizer.apply_chat_template(prompt_msgs + [{"role": "assistant", "content": chosen_text}], tokenize=True))
            r_len = len(tokenizer.apply_chat_template(prompt_msgs + [{"role": "assistant", "content": rejected_text}], tokenize=True))
            if max(c_len, r_len) > 2048:
                skipped_count += 1
                print(f"[{idx:02d}/{len(records)}] SKIP (too long: {c_len}/{r_len}) | {user_prompt[:55]}", flush=True)
                continue

            new_pairs.append({
                "prompt": prompt_msgs,
                "chosen": [{"role": "assistant", "content": chosen_text}],
                "rejected": [{"role": "assistant", "content": rejected_text}],
            })
            print(
                f"[{idx:02d}/{len(records)}] {mode:9s} pass={len(passing)}/4 rej_rew={worst_rejected[1].reward:.3f} toks={c_len}/{r_len} | {user_prompt[:50]}",
                flush=True,
            )
    finally:
        scorer.close()

    # Merge with existing 53 strict pairs from noover-r32-9-preferences-strict.jsonl
    existing_path = root / "data/noover-r32-9-preferences-strict.jsonl"
    existing_pairs = [
        json.loads(line)
        for line in existing_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # Filter existing pairs to <=2048 tokens just in case
    kept_existing = []
    for pair in existing_pairs:
        c_len = len(tokenizer.apply_chat_template(pair["prompt"] + pair["chosen"], tokenize=True))
        r_len = len(tokenizer.apply_chat_template(pair["prompt"] + pair["rejected"], tokenize=True))
        if max(c_len, r_len) <= 2048:
            kept_existing.append(pair)

    all_pairs = kept_existing + new_pairs
    out_path = root / "data/noover-r32-9-dpo-v3.jsonl"
    out_path.write_text(
        "\n".join(json.dumps(p, ensure_ascii=True) for p in all_pairs) + "\n",
        encoding="utf-8",
    )
    print(
        f"\nDone! Saved {len(all_pairs)} DPO pairs to {out_path} "
        f"({len(kept_existing)} existing strict + {on_policy_count} new on-policy + {mixed_count} new gold+rej; skipped={skipped_count})",
        flush=True,
    )


if __name__ == "__main__":
    main()
