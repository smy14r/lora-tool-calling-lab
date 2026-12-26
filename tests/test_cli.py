import json
from pathlib import Path

from reliable_tool_calling_lora.cli import main
from reliable_tool_calling_lora.evaluation import load_cases

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "data" / "smoke_cases.jsonl"
PREDICTIONS = ROOT / "data" / "smoke_predictions.jsonl"


def test_smoke_data_and_evaluation_are_reproducible(tmp_path, capsys):
    assert main(["verify-data", "--cases", str(CASES)]) == 0
    assert len(load_cases(CASES)) == 12
    output = tmp_path / "evaluation"
    assert (
        main(
            [
                "evaluate",
                "--cases",
                str(CASES),
                "--predictions",
                str(PREDICTIONS),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    metrics = json.loads((output / "metrics.json").read_text())
    assert metrics["execution_success"] == {"numerator": 7, "denominator": 10, "rate": 0.7}
    assert metrics["no_call_correct"] == {"numerator": 1, "denominator": 2, "rate": 0.5}
    assert len((output / "results.jsonl").read_text().splitlines()) == 12
    assert "12" in capsys.readouterr().out


def test_missing_predictions_fail_instead_of_changing_denominator(tmp_path, capsys):
    predictions = tmp_path / "partial.jsonl"
    predictions.write_text('{"id":"length-km","raw_output":"{}"}\n')
    output = tmp_path / "evaluation"
    assert (
        main(
            [
                "evaluate",
                "--cases",
                str(CASES),
                "--predictions",
                str(predictions),
                "--output",
                str(output),
            ]
        )
        == 2
    )
    assert "missing" in capsys.readouterr().err
    assert not output.exists()


def test_duplicate_predictions_are_explicit_errors(tmp_path, capsys):
    predictions = tmp_path / "duplicates.jsonl"
    line = '{"id":"length-km","raw_output":"{}"}\n'
    predictions.write_text(line * 2)
    assert (
        main(
            [
                "evaluate",
                "--cases",
                str(CASES),
                "--predictions",
                str(predictions),
                "--output",
                str(tmp_path / "output"),
            ]
        )
        == 2
    )
    assert "duplicate" in capsys.readouterr().err


def test_existing_run_directory_is_not_overwritten(tmp_path, capsys):
    output = tmp_path / "existing"
    output.mkdir()
    marker = output / "metrics.json"
    marker.write_text("existing results\n")
    assert (
        main(
            [
                "evaluate",
                "--cases",
                str(CASES),
                "--predictions",
                str(PREDICTIONS),
                "--output",
                str(output),
            ]
        )
        == 2
    )
    assert "exists" in capsys.readouterr().err
    assert marker.read_text() == "existing results\n"
