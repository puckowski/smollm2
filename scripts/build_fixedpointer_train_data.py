import hashlib
import json
import re
from pathlib import Path


ROOT = Path(__file__).parents[1]
SOURCE = ROOT / "data" / "threejsfixedpointer4"
OUTPUT = SOURCE / "train-data.jsonl"
SYSTEM = (
    "You are a concise Three.js coding assistant. Return one complete standalone index.html "
    "using Three.js 0.180.0 ES modules. Keep it focused, readable, interactive when requested, "
    "responsive, and free of external assets."
)
STAGES = [
    "threejs",
    "threejs-variants",
    "threejs-variants-2",
    "threejs-variants-3",
    "threejs-interactive",
    "threejs-minecraft-concepts",
    "threejs-mini-games",
]


def normalize_html(html: str) -> str:
    html = html.replace("\r\n", "\n").replace("\r", "\n").strip()
    lowered = html.lower()
    if "<!doctype html>" in lowered and "</script>" in lowered:
        if "</body>" not in lowered:
            html += "\n</body>"
        if "</html>" not in lowered:
            html += "\n</html>"
    return html + "\n"


def slug_prompt(path: Path) -> str:
    words = re.sub(r"^\d+[-_]", "", path.parent.name).replace("-", " ").replace("_", " ")
    return f"Create a standalone Three.js index.html demonstrating {words}."


def load_prompt_map(stage: str) -> dict[str, str]:
    source_jsonl = SOURCE / f"{stage}_train.jsonl"
    if not source_jsonl.exists():
        return {}
    prompts = {}
    for line in source_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        messages = record.get("messages", [])
        prompt = next((item.get("content") for item in messages if item.get("role") == "user"), None)
        assistant = next((item.get("content") for item in messages if item.get("role") == "assistant"), None)
        if isinstance(assistant, dict):
            assistant = assistant.get("value")
        if isinstance(prompt, str) and isinstance(assistant, str):
            prompts[hashlib.sha256(normalize_html(assistant).encode("utf-8")).hexdigest()] = prompt
    return prompts


def make_record(path: Path, prompt_map: dict[str, str]) -> dict:
    html = normalize_html(path.read_text(encoding="ascii"))
    digest = hashlib.sha256(html.encode("utf-8")).hexdigest()
    prompt = prompt_map.get(digest, slug_prompt(path))
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": html},
        ]
    }


def serialize(records: list[dict]) -> str:
    return "".join(json.dumps(record, ensure_ascii=True, separators=(",", ":")) + "\n" for record in records)


def main() -> None:
    all_records = []
    stage_counts = {}
    seen_documents = set()
    prompt_counts = {}
    duplicate_documents = []
    for stage in STAGES:
        stage_dir = SOURCE / stage
        prompt_map = load_prompt_map(stage)
        stage_records = []
        for path in sorted(stage_dir.glob("**/index.html")):
            record = make_record(path, prompt_map)
            prompt = record["messages"][1]["content"]
            document_digest = hashlib.sha256(record["messages"][2]["content"].encode("utf-8")).hexdigest()
            relative_path = str(path.relative_to(SOURCE)).replace("\\", "/")
            if document_digest in seen_documents:
                duplicate_documents.append(relative_path)
                continue
            seen_documents.add(document_digest)
            prompt_counts[prompt] = prompt_counts.get(prompt, 0) + 1
            if prompt_counts[prompt] > 1:
                variant = path.parent.name
                record["messages"][1]["content"] = f"{prompt} Use the {variant} variant."
            stage_records.append(record)
            all_records.append(record)
        stage_counts[stage] = len(stage_records)
        stage_output = SOURCE / "stages" / f"{len(stage_counts):02d}-{stage}" / "train-data.jsonl"
        stage_output.parent.mkdir(parents=True, exist_ok=True)
        stage_output.write_text(serialize(stage_records), encoding="ascii", newline="\n")

    OUTPUT.write_text(serialize(all_records), encoding="ascii", newline="\n")
    manifest = {
        "name": "threejsfixedpointer4-staged-sft",
        "source": SOURCE.name,
        "system_message": SYSTEM,
        "record_count": len(all_records),
        "duplicate_documents_removed": len(duplicate_documents),
        "repeated_prompts_disambiguated": sum(count - 1 for count in prompt_counts.values() if count > 1),
        "stage_counts": stage_counts,
        "stages": [
            {
                "name": stage,
                "order": index,
                "path": f"stages/{index:02d}-{stage}/train-data.jsonl",
                "records": stage_counts[stage],
            }
            for index, stage in enumerate(STAGES, 1)
        ],
        "duplicate_paths": duplicate_documents,
    }
    (SOURCE / "train-data-manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=True) + "\n", encoding="ascii", newline="\n"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()