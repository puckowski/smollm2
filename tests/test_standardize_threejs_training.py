import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "standardize_threejs_training.py"
SPEC = importlib.util.spec_from_file_location("standardize_threejs_training", SCRIPT)
standardizer = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(standardizer)


def record(prompt: str, answer: str, system: str = "legacy") -> dict:
    return {"messages": [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": answer},
    ]}


def test_standardize_records_prefers_complete_duplicate_and_normalizes_messages() -> None:
    truncated = "<!doctype html><body><script>const scene = new THREE.Scene();</script>"
    complete = truncated + "</body></html>"

    records, report = standardizer.standardize_records([
        record(" Create   a demo. ", truncated),
        record("Create a demo.", complete),
    ])

    assert len(records) == 1
    assert records[0]["messages"][0]["content"] == standardizer.SYSTEM_MESSAGE
    assert records[0]["messages"][1]["content"] == "Create a demo."
    assert records[0]["messages"][2]["content"] == complete + "\n"
    assert report["duplicates_removed"] == 1


def test_normalize_document_closes_only_opened_html_wrapper() -> None:
    html = "<!doctype html>\r\n<html>\r\n<body>\r\n<script>const value = 1;</script>"

    assert standardizer.normalize_document(html).endswith("</script>\n</body>\n</html>\n")
    fragment = "<!doctype html><script>const value = 1;</script>"
    normalized = standardizer.normalize_document(fragment)
    assert normalized.startswith('<!doctype html>\n<html lang="en">\n<body><script>')
    assert normalized.endswith("</script>\n</body>\n</html>\n")