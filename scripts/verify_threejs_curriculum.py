import json
from pathlib import Path

from smollm2_lora.browser_reward import BrowserRewardScorer

ROOT = Path(__file__).parents[1] / "data" / "threejs-curriculum-v1"


def main() -> None:
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    scorer = BrowserRewardScorer(timeout_ms=15000, settle_ms=500)
    results = []
    try:
        for index, record in enumerate(manifest["records"], 1):
            html = (ROOT / record["path"]).read_text(encoding="ascii")
            result = scorer.score(html, record["prompt"])
            results.append({"path": record["path"], "category": record["category"], **result.__dict__})
            print(f"{index}/{len(manifest['records'])} {record['path']} reward={result.reward:.3f}", flush=True)
    finally:
        scorer.close()
    summary = {
        "count": len(results),
        "passed": sum(item["reward"] >= 0.7 and not item["errors"] for item in results),
        "syntax_failures": sum(item["syntax_failure"] for item in results),
        "runtime_exceptions": sum(item["runtime_exception"] for item in results),
        "mean_reward": sum(item["reward"] for item in results) / len(results),
    }
    report = {"summary": summary, "results": results}
    (ROOT / "verification-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
