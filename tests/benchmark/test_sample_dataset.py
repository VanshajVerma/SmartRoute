"""Contract tests for the local, illustrative sample dataset."""

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "datasets" / "sample_prompts.jsonl"
METADATA = ROOT / "datasets" / "sample_prompts.meta.json"
TASK_TYPES = {
    "general",
    "summarization",
    "classification",
    "extraction",
    "math",
    "coding",
    "reasoning",
    "long_context",
}


def load_records() -> list[dict]:
    lines = DATASET.read_text(encoding="utf-8").splitlines()
    assert lines and all(line.strip() for line in lines)
    return [json.loads(line) for line in lines]


def test_jsonl_records_have_valid_schema_and_unique_content() -> None:
    records = load_records()
    assert len(records) == 100
    assert 100 <= len(records) <= 300

    required = {"id", "task_type", "prompt", "difficulty", "tags"}
    for row in records:
        assert isinstance(row, dict)
        assert required <= row.keys() <= required | {"expected_output"}
        for field in ("id", "task_type", "prompt", "difficulty"):
            assert isinstance(row[field], str) and row[field].strip()
        assert row["task_type"] in TASK_TYPES
        assert row["difficulty"] in {"easy", "medium", "hard"}
        assert isinstance(row["tags"], list) and row["tags"]
        assert all(isinstance(tag, str) and tag.strip() for tag in row["tags"])
        if "expected_output" in row:
            assert isinstance(row["expected_output"], str)
            assert row["expected_output"].strip()

    assert len({row["id"] for row in records}) == len(records)
    assert len({row["prompt"] for row in records}) == len(records)
    assert {row["task_type"] for row in records} == TASK_TYPES
    assert {row["difficulty"] for row in records} == {"easy", "medium", "hard"}


def test_metadata_matches_the_dataset() -> None:
    records = load_records()
    metadata = json.loads(METADATA.read_text(encoding="utf-8"))
    assert re.fullmatch(r"\d+\.\d+\.\d+", metadata["version"])
    assert metadata["source"].strip()
    assert metadata["description"].strip()
    assert metadata["dataset_file"] == DATASET.name
    assert metadata["prompt_count"] == len(records)
    assert metadata["task_type_counts"] == dict(
        Counter(row["task_type"] for row in records)
    )
    assert isinstance(metadata["limitations"], list) and metadata["limitations"]
    assert all(
        isinstance(item, str) and item.strip() for item in metadata["limitations"]
    )
    limitations = " ".join(metadata["limitations"]).lower()
    assert "not scientifically representative" in limitations
    assert "not observed model outputs" in limitations


def test_long_context_includes_a_substantial_source_passage() -> None:
    records = load_records()
    passages = [
        row["prompt"].split("\n\nQuestion:", 1)[0]
        for row in records
        if row["task_type"] == "long_context" and "\n\nQuestion:" in row["prompt"]
    ]
    assert any(len(re.findall(r"\b[\w'-]+\b", passage)) >= 1000 for passage in passages)
