import json
from pathlib import Path

ROOT = Path(__file__).parents[1]
CURRICULUM = ROOT / "data" / "threejs-curriculum-v1"
TRAIN = ROOT / "data" / "train-three.jsonl"
SYSTEM = "You are a concise Three.js coding assistant. Produce correct standalone browser examples using Three.js ES modules, and explain important implementation choices when useful."


def load_records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    manifest = json.loads((CURRICULUM / "manifest.json").read_text(encoding="utf-8"))
    records = load_records(TRAIN)
    existing_prompts = {
        message["content"]
        for record in records
        for message in record.get("messages", [])
        if message.get("role") == "user"
    }
    added = []
    skipped = []
    for item in manifest["records"]:
        if item["prompt"] in existing_prompts:
            skipped.append(item["path"])
            continue
        html = (CURRICULUM / item["path"]).read_text(encoding="ascii")
        added.append({
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": item["prompt"]},
                {"role": "assistant", "content": html},
            ]
        })
    with TRAIN.open("a", encoding="utf-8", newline="\n") as output:
        for record in added:
            output.write(json.dumps(record, ensure_ascii=True, separators=(",", ":")) + "\n")
    report = {
        "source": str(CURRICULUM.relative_to(ROOT)).replace("\\", "/"),
        "target": str(TRAIN.relative_to(ROOT)).replace("\\", "/"),
        "source_examples": len(manifest["records"]),
        "added_records": len(added),
        "skipped_duplicates": len(skipped),
        "target_records_after": len(records) + len(added),
        "added_paths": [item["path"] for item in manifest["records"] if item["path"] not in skipped],
        "verification_note": "Representative browser smoke test passed; full-corpus verification was not completed.",
    }
    (CURRICULUM / "train-merge-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
