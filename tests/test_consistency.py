import json

import pytest

from reliable_tool_calling_lora import inference
from reliable_tool_calling_lora.cli import main
from reliable_tool_calling_lora.consistency import evaluate_consistency
from reliable_tool_calling_lora.evaluation import EvaluationCase
from reliable_tool_calling_lora.inference import GeneratedText, SamplingConfig, run_inference
from reliable_tool_calling_lora.uncertainty import FamilyObservation, bootstrap_families


def sampled_runs(tmp_path, monkeypatch):
    cases = [
        EvaluationCase(
            "call",
            "Convert one metre to centimetres.",
            ("convert_length",),
            {
                "name": "convert_length",
                "arguments": {"value": 1, "from_unit": "m", "to_unit": "cm"},
            },
            {"value": 100, "unit": "cm"},
            "conversion",
            "test",
        ),
        EvaluationCase(
            "no-call",
            "Unsupported task.",
            ("convert_length",),
            {"name": None, "arguments": {}},
            None,
            "abstention",
            "test",
        ),
        EvaluationCase(
            "always",
            "Always convert one metre to centimetres.",
            ("convert_length",),
            {
                "name": "convert_length",
                "arguments": {"value": 1, "from_unit": "m", "to_unit": "cm"},
            },
            {"value": 100, "unit": "cm"},
            "conversion",
            "test",
        ),
    ]

    class Runner:
        def __init__(self, device, seed):
            self.seed = seed

        def metadata(self):
            return {
                "device": "cpu",
                "dtype": "torch.float32",
                "chat_template": "test",
                "torch_version": "fixture",
                "transformers_version": "fixture",
                "peft_version": None,
            }

        def generate(self, messages, max_new_tokens, context_limit, *, sampling, seed):
            assert sampling == SamplingConfig()
            assert isinstance(seed, int)
            value = (
                1
                if self.seed < 7
                or messages[-1]["content"].endswith("Unsupported task.")
                or messages[-1]["content"].endswith("Always convert one metre to centimetres.")
                else 2
            )
            call = {
                "arguments": {
                    "to_unit": "cm",
                    "value": float(value) if self.seed % 2 else value,
                    "from_unit": "m",
                },
                "name": "convert_length",
            }
            return GeneratedText(json.dumps(call), json.dumps(messages), 100, [1], 0.01, True)

    monkeypatch.setattr(inference, "QwenRunner", Runner)
    runs = [tmp_path / f"seed-{seed}" for seed in range(10)]
    for seed, path in enumerate(runs):
        run_inference(cases, path, seed=seed, sampling=SamplingConfig())
    return cases, runs


def test_exact_ten_run_metrics_separate_success_from_agreement(tmp_path, monkeypatch):
    cases, runs = sampled_runs(tmp_path, monkeypatch)
    output = tmp_path / "report"
    assert (
        main(
            [
                "evaluate-consistency",
                "--cases",
                str(runs[0] / "cases.jsonl"),
                "--runs",
                *(str(run) for run in reversed(runs)),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    metrics = json.loads((output / "metrics.json").read_text())
    execution, abstention = metrics["execution"], metrics["no_call"]
    assert execution["mean_per_generation_success"] == {
        "numerator": 17,
        "denominator": 20,
        "rate": 0.85,
    }
    assert execution["all_generations_success"]["rate"] == 0.5
    assert execution["at_least_one_success"]["rate"] == 1
    assert execution["success_count_distribution"]["7"] == 1
    assert execution["success_count_distribution"]["10"] == 1
    assert execution["call_agreement"]["rate"] == 0.85
    assert abstention["mean_per_generation_success"]["rate"] == 0
    assert abstention["at_least_one_success"]["rate"] == 0
    assert abstention["call_agreement"]["rate"] == 1
    records = [json.loads(line) for line in (output / "per_request.jsonl").read_text().splitlines()]
    assert records[0]["success_by_seed"] == [True] * 7 + [False] * 3
    assert json.loads((output / "metadata.json").read_text())["seeds"] == list(range(10))
    with pytest.raises(FileExistsError):
        evaluate_consistency(cases, runs, output)


def test_invalid_outputs_never_count_as_call_agreement(tmp_path, monkeypatch):
    cases, runs = sampled_runs(tmp_path, monkeypatch)
    for run in runs:
        (run / "predictions.jsonl").write_text(
            "".join(json.dumps({"id": case.id, "raw_output": "not JSON"}) + "\n" for case in cases)
        )
    output = tmp_path / "invalid-report"
    evaluate_consistency(cases, runs, output)
    metrics = json.loads((output / "metrics.json").read_text())
    for label in ("execution", "no_call"):
        assert metrics[label]["mean_per_generation_success"]["rate"] == 0
        assert metrics[label]["call_agreement"]["rate"] == 0


@pytest.mark.parametrize(
    "violation", ["count", "duplicate-path", "completion", "seed", "protocol", "cases"]
)
def test_incomplete_or_incompatible_repetitions_fail_before_report(
    tmp_path, monkeypatch, violation
):
    cases, runs = sampled_runs(tmp_path, monkeypatch)
    if violation == "count":
        runs = runs[:9]
    elif violation == "duplicate-path":
        runs[-1] = runs[0]
    elif violation == "cases":
        path = runs[-1] / "cases.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["request"] += " Changed."
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    else:
        path = runs[-1] / "run.json"
        metadata = json.loads(path.read_text())
        if violation == "completion":
            metadata["status"] = "failed"
        elif violation == "seed":
            metadata["seed"] = 0
        else:
            metadata["temperature"] = 0.8
        path.write_text(json.dumps(metadata))
    output = tmp_path / "invalid-report"
    with pytest.raises(ValueError):
        evaluate_consistency(cases, runs, output)
    assert not output.exists()


def test_bootstrap_keeps_whole_families_and_is_order_stable():
    observations = [
        FamilyObservation(f"{family}-{index}", str(family), int(family >= 2), 1)
        for family in range(4)
        for index in range(4)
    ]
    interval = bootstrap_families(observations)
    assert interval["point_estimate"] == 0.5
    assert interval["lower"] == 0 and interval["upper"] == 1
    assert interval["family_count"] == 4 and interval["requests"] == 16
    assert interval == bootstrap_families(list(reversed(observations)))


def test_bootstrap_is_request_weighted_not_an_average_of_family_rates():
    observations = [FamilyObservation("success", "small", 1, 1)]
    observations.extend(FamilyObservation(f"failure-{i}", "large", 0, 1) for i in range(9))
    interval = bootstrap_families(observations)
    assert interval["point_estimate"] == 0.1
    assert interval["lower"] == 0 and interval["upper"] == 1


def test_uninformative_bootstrap_intervals_are_explicit():
    empty = bootstrap_families([])
    single = bootstrap_families([FamilyObservation("one", "only", 7, 10)])
    degenerate = bootstrap_families(
        [FamilyObservation("one", "a", 0, 10), FamilyObservation("two", "b", 0, 10)]
    )
    assert empty["status"] == "not_applicable" and empty["point_estimate"] is None
    assert single["status"] == "insufficient_families" and single["point_estimate"] == 0.7
    assert degenerate["status"] == "degenerate" and degenerate["point_estimate"] == 0
    for interval in (empty, single, degenerate):
        assert interval["lower"] is None and interval["upper"] is None


@pytest.mark.parametrize(
    "observation",
    [
        FamilyObservation("missing", None, 1, 1),
        FamilyObservation("invalid", "family", 2, 1),
        FamilyObservation("empty", "family", 0, 0),
    ],
)
def test_invalid_bootstrap_observations_fail_explicitly(observation):
    with pytest.raises(ValueError):
        bootstrap_families([observation])


@pytest.mark.parametrize("sampled", [False, True])
def test_uncertainty_cli_preserves_sample_counts_and_rejects_overwrite(
    tmp_path, monkeypatch, capsys, sampled
):
    cases, runs = sampled_runs(tmp_path, monkeypatch)
    source = (
        ["--runs", *(str(run) for run in runs)]
        if sampled
        else ["--predictions", str(runs[0] / "predictions.jsonl")]
    )
    output = tmp_path / "uncertainty"
    command = [
        "evaluate-uncertainty",
        "--cases",
        str(runs[0] / "cases.jsonl"),
        *source,
        "--output",
        str(output),
    ]
    assert main(command) == 0
    metrics = json.loads((output / "metrics.json").read_text())
    name = "mean_per_generation_success" if sampled else "success"
    execution = metrics["execution"][name]
    assert execution["point_estimate"] == (0.85 if sampled else 1)
    assert execution["denominator"] == (20 if sampled else 2)
    assert execution["requests"] == 2 and execution["family_count"] == 1
    assert execution["status"] == "insufficient_families" and execution["lower"] is None
    if sampled:
        assert metrics["execution"]["all_generations_success"]["point_estimate"] == 0.5
        assert metrics["no_call"]["call_agreement"]["point_estimate"] == 1
    assert "no model inference performed" in capsys.readouterr().out
    before = (output / "metrics.json").read_bytes()
    assert main(command) == 2
    assert (output / "metrics.json").read_bytes() == before
    assert "exists" in capsys.readouterr().err


def test_uncertainty_cli_does_not_invent_families(tmp_path, monkeypatch, capsys):
    _, runs = sampled_runs(tmp_path, monkeypatch)
    path = runs[0] / "cases.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    del rows[0]["family_id"]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    output = tmp_path / "uncertainty"
    assert (
        main(
            [
                "evaluate-uncertainty",
                "--cases",
                str(path),
                "--predictions",
                str(runs[0] / "predictions.jsonl"),
                "--output",
                str(output),
            ]
        )
        == 2
    )
    assert "family_id" in capsys.readouterr().err
    assert not output.exists()
