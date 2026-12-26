import json
from pathlib import Path

import pytest

from reliable_tool_calling_lora.archive import archive_path, sha256, verify_archive, verify_run
from reliable_tool_calling_lora.evaluation import (
    case_to_record,
    evaluate_case,
    load_cases,
    load_predictions,
    summarize,
)
from reliable_tool_calling_lora.inference import MODEL_ID, MODEL_REVISION, build_messages

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def fixture_run(tmp_path):
    path = tmp_path / "evidence/fixture"
    path.mkdir(parents=True)
    cases = load_cases(ROOT / "data/smoke_cases.jsonl")
    predictions = load_predictions(ROOT / "data/smoke_predictions.jsonl", cases)
    records = [evaluate_case(case, predictions[case.id]) for case in cases]
    for name, rows in (
        ("cases", [case_to_record(case) for case in cases]),
        ("predictions", [{"id": case.id, "raw_output": predictions[case.id]} for case in cases]),
        ("results", records),
        (
            "generations",
            [
                {
                    "id": case.id,
                    "messages": build_messages(case),
                    "generated_token_ids": [1],
                    "output_tokens": 1,
                    "prompt_tokens": 10,
                    "stopped_on_eos": False,
                    "output_limit_reached": False,
                }
                for case in cases
            ],
        ),
    ):
        (path / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    metrics = summarize(records)
    (path / "metrics.json").write_text(json.dumps(metrics))
    metadata = {
        "status": "completed",
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "chat_template": "fixture-template",
        "completed_predictions": len(cases),
        "cases_sha256": sha256(path / "cases.jsonl"),
        "selected_case_ids": [case.id for case in cases],
        "do_sample": False,
        "num_beams": 1,
        "mode": "zero-shot",
        "demonstration_ids": [],
        "max_new_tokens": 256,
        "context_limit": 8192,
    }
    (path / "run.json").write_text(json.dumps(metadata))
    entry = {
        "path": "evidence/fixture",
        "predictions": len(cases),
        "metrics": metrics,
        "adapter": None,
    }
    return tmp_path, path, entry


def test_run_reexecution_accepts_fixtures_and_rejects_changed_scores(fixture_run):
    root, path, entry = fixture_run
    records, capped = verify_run(root, entry, (), "fixture-template")
    assert len(records) == 12 and capped == 0
    metrics = json.loads((path / "metrics.json").read_text())
    metrics["execution_success"]["numerator"] += 1
    (path / "metrics.json").write_text(json.dumps(metrics))
    with pytest.raises(ValueError, match="saved metric mismatch"):
        verify_run(root, entry, (), "fixture-template")


def test_run_reexecution_preserves_legacy_wrapped_metrics(fixture_run):
    root, path, entry = fixture_run
    entry["metrics"] = {"metrics": entry["metrics"]}
    (path / "metrics.json").write_text(json.dumps(entry["metrics"]))
    records, _ = verify_run(root, entry, (), "fixture-template")
    assert len(records) == 12


@pytest.mark.parametrize("mutation", ["prompt", "cap", "missing_prediction"])
def test_run_reexecution_rejects_diagnostic_or_denominator_changes(fixture_run, mutation):
    root, path, entry = fixture_run
    if mutation == "missing_prediction":
        predictions = (path / "predictions.jsonl").read_text().splitlines()
        (path / "predictions.jsonl").write_text("\n".join(predictions[:-1]) + "\n")
        expected = "prediction ids mismatch"
    else:
        details = [
            json.loads(line) for line in (path / "generations.jsonl").read_text().splitlines()
        ]
        if mutation == "prompt":
            details[0]["messages"][-1]["content"] = "different request"
            expected = "generation diagnostics mismatch"
        else:
            details[0]["output_limit_reached"] = True
            expected = "generation cap flag mismatch"
        (path / "generations.jsonl").write_text("".join(json.dumps(row) + "\n" for row in details))
    with pytest.raises(ValueError, match=expected):
        verify_run(root, entry, (), "fixture-template")


def test_archive_rejects_modified_files_and_outside_paths(tmp_path):
    (tmp_path / "evidence").mkdir()
    data = tmp_path / "record.json"
    data.write_text("{}")
    index = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "files_sha256": {"record.json": sha256(data)},
    }
    (tmp_path / "evidence/index.json").write_text(json.dumps(index))
    data.write_text('{"modified":true}')
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_archive(tmp_path)
    for path in ("../outside.json", str(tmp_path.parent / "outside.json")):
        with pytest.raises(ValueError, match="inside root"):
            archive_path(tmp_path, path)


def test_public_archive_reexecutes_and_readme_matches_actual_results():
    summary = verify_archive(ROOT)
    assert summary.predictions_by_study == {
        "uci-retail-v1": 1000,
        "targeted-retail-v1": 1900,
        "balanced-retail-v1": 2200,
    }
    index = json.loads((ROOT / "evidence/index.json").read_text())
    table = {}
    for entry in index["runs"]:
        if entry["study"] == "balanced-retail-v1" and entry["phase"] == "test":
            field = (
                "execution_success" if entry["group"] == "complete_totals" else "no_call_correct"
            )
            table[entry["setting"], entry["group"]] = entry["metrics"][field]["numerator"]
    settings = {"Zero-shot": "zero-shot", "Few-shot": "few-shot"}
    settings.update({f"Original LoRA seed {seed}": f"old-lora-{seed}" for seed in range(3)})
    settings.update({f"Balanced LoRA seed {seed}": f"balanced-lora-{seed}" for seed in range(3)})
    lines = (ROOT / "README.md").read_text().splitlines()
    for label, setting in settings.items():
        values = [
            table[setting, group]
            for group in ("complete_totals", "missing_prices", "missing_quantities")
        ]
        assert f"| {label} | {' | '.join(map(str, values))} |" in lines
