import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from reliable_tool_calling_lora import inference
from reliable_tool_calling_lora.cli import main
from reliable_tool_calling_lora.evaluation import load_cases
from reliable_tool_calling_lora.inference import (
    GeneratedText,
    SamplingConfig,
    build_messages,
    check_token_budget,
    run_inference,
    select_cases,
    select_demonstrations,
)
from reliable_tool_calling_lora.pilot import build_pilot


class FakeRunner:
    def __init__(self, device, seed):
        self.device = device

    def metadata(self):
        return {"device": "cpu", "dtype": "float32", "chat_template": "test template"}

    def generate(self, messages, max_new_tokens, context_limit):
        return GeneratedText(
            raw_output='Here is the call: {"name":null,"arguments":{}}  ',
            rendered_prompt=json.dumps(messages),
            prompt_tokens=100,
            generated_token_ids=[1, 2, 3],
            latency_seconds=0.01,
            stopped_on_eos=True,
        )


def test_prompts_include_schemas_but_never_current_targets():
    splits = build_pilot()
    case = splits["validation"][0]
    changed = replace(
        case,
        reference_call={"name": "SECRET_REFERENCE", "arguments": {"secret": 123}},
        expected_result={"secret": "SECRET_RESULT"},
    )
    assert build_messages(case) == build_messages(changed)
    messages = build_messages(case)
    assert messages[-1]["role"] == "user"
    assert case.request in messages[-1]["content"]
    assert "parameters" in messages[-1]["content"]
    assert "lookup_record" not in messages[-1]["content"]
    assert "exactly one JSON object" in messages[0]["content"]


def test_demonstrations_are_balanced_training_only_and_cannot_overlap_eval():
    splits = build_pilot()
    demos = select_demonstrations(splits["train"])
    assert len(demos) == 5
    assert {case.reference_call["name"] for case in demos} == {
        "convert_length",
        "add_days",
        "calculate_total",
        "filter_catalog",
        None,
    }
    with pytest.raises(ValueError, match="training"):
        select_demonstrations(splits["validation"])
    selected = select_cases(splits["train"], 5, demos)
    assert {case.id for case in selected}.isdisjoint(case.id for case in demos)
    assert len({case.reference_call["name"] for case in selected}) == 5
    messages = build_messages(splits["validation"][0], demos)
    assert sum(message["role"] == "assistant" for message in messages) == 5
    assert messages[-1]["content"].endswith(splits["validation"][0].request)


@pytest.mark.parametrize(
    ("prompt_tokens", "max_new_tokens", "limit"),
    [(100, 20, 119), (100, 0, 200), (100, 20, 0)],
)
def test_invalid_or_overflowing_token_budgets_are_rejected(prompt_tokens, max_new_tokens, limit):
    with pytest.raises(ValueError):
        check_token_budget(prompt_tokens, max_new_tokens, limit)
    check_token_budget(100, 20, 120)


def test_runner_preserves_raw_outputs_and_records_selected_cases(tmp_path, monkeypatch):
    monkeypatch.setattr(inference, "QwenRunner", FakeRunner)
    output = tmp_path / "run"
    cases = build_pilot()["validation"]
    run_inference(cases, output, limit=5)
    saved_cases = load_cases(output / "cases.jsonl")
    assert len(saved_cases) == 5
    assert len({case.reference_call["name"] for case in saved_cases}) == 5
    predictions = [
        json.loads(line) for line in (output / "predictions.jsonl").read_text().splitlines()
    ]
    assert predictions[0]["raw_output"].startswith("Here is the call:")
    assert predictions[0]["raw_output"].endswith("  ")
    metadata = json.loads((output / "run.json").read_text())
    assert metadata["status"] == "completed"
    assert metadata["mode"] == "zero-shot"
    assert metadata["selected_case_ids"] == [case.id for case in saved_cases]
    assert (
        metadata["cases_sha256"]
        == hashlib.sha256((output / "cases.jsonl").read_bytes()).hexdigest()
    )
    assert (
        main(
            [
                "evaluate",
                "--cases",
                str(output / "cases.jsonl"),
                "--predictions",
                str(output / "predictions.jsonl"),
                "--output",
                str(tmp_path / "evaluation"),
            ]
        )
        == 0
    )
    metrics = json.loads((tmp_path / "evaluation" / "metrics.json").read_text())
    assert metrics["json_valid"]["numerator"] == 0
    with pytest.raises(FileExistsError):
        run_inference(cases, output)


def test_generation_failure_marks_run_incomplete_and_surfaces_error(tmp_path, monkeypatch):
    class FailingRunner(FakeRunner):
        def generate(self, messages, max_new_tokens, context_limit):
            raise RuntimeError("generation failed")

    monkeypatch.setattr(inference, "QwenRunner", FailingRunner)
    output = tmp_path / "failed"
    with pytest.raises(RuntimeError, match="generation failed"):
        run_inference(build_pilot()["validation"], output, limit=1)
    metadata = json.loads((output / "run.json").read_text())
    assert metadata["status"] == "failed"
    assert "generation failed" in metadata["error"]


@pytest.mark.parametrize("stopped_on_eos", [False, True])
def test_output_cap_is_recorded_without_repairing_predictions(
    tmp_path, monkeypatch, stopped_on_eos
):
    class CappedRunner(FakeRunner):
        def generate(self, messages, max_new_tokens, context_limit):
            generated = super().generate(messages, max_new_tokens, context_limit)
            return replace(generated, stopped_on_eos=stopped_on_eos)

    monkeypatch.setattr(inference, "QwenRunner", CappedRunner)
    output = tmp_path / "capped"
    run_inference(build_pilot()["validation"], output, limit=1, max_new_tokens=3)
    detail = json.loads((output / "generations.jsonl").read_text())
    assert detail["output_tokens"] == 3
    assert detail["output_limit_reached"] is (not stopped_on_eos)
    assert json.loads((output / "predictions.jsonl").read_text())["raw_output"].startswith(
        "Here is the call:"
    )


@pytest.mark.parametrize("sample", [False, True])
def test_tokenizer_decodes_only_new_tokens_without_cleaning_text(sample):
    torch = pytest.importorskip("torch")

    class Inputs(dict):
        def to(self, device):
            return self

    class Tokenizer:
        model_max_length = 128
        pad_token_id = 0

        def apply_chat_template(self, messages, **kwargs):
            assert kwargs == {"tokenize": False, "add_generation_prompt": True}
            return "rendered input prompt"

        def __call__(self, prompt, **kwargs):
            assert kwargs["truncation"] is False
            assert kwargs["add_special_tokens"] is False
            return Inputs(input_ids=torch.tensor([[10, 11]]), attention_mask=torch.tensor([[1, 1]]))

        def decode(self, tokens, **kwargs):
            assert tokens == [20, 99]
            assert kwargs["clean_up_tokenization_spaces"] is False
            return '  ```json\n{"name":null,"arguments":{}}\n```  '

    class Model:
        def generate(self, **kwargs):
            assert kwargs["do_sample"] is sample
            assert kwargs["num_beams"] == 1
            if sample:
                assert kwargs["temperature"] == 0.7
                assert kwargs["top_p"] == 0.9
                assert kwargs["top_k"] == 0
            else:
                assert not {"temperature", "top_p", "top_k"} & kwargs.keys()
            return torch.tensor([[10, 11, 20, 99]])

    runner = inference.QwenRunner.__new__(inference.QwenRunner)
    runner._torch = torch
    runner._tokenizer = Tokenizer()
    runner._model = Model()
    runner.device = "cpu"
    runner._model_context_limit = 128
    runner._eos_ids = [99]
    generated = runner.generate(
        [{"role": "user", "content": "request"}],
        2,
        128,
        sampling=SamplingConfig() if sample else None,
        seed=17 if sample else None,
    )
    assert generated.raw_output == '  ```json\n{"name":null,"arguments":{}}\n```  '
    assert generated.prompt_tokens == 2
    assert generated.generated_token_ids == [20, 99]
    assert generated.stopped_on_eos is True
    with pytest.raises(ValueError, match="no truncation"):
        runner.generate([{"role": "user", "content": "request"}], 127, 128)


def test_test_sets_require_explicit_final_evaluation_flag(tmp_path, monkeypatch, capsys):
    from reliable_tool_calling_lora.pilot import write_pilot

    monkeypatch.setattr(inference, "QwenRunner", FakeRunner)
    data = tmp_path / "pilot"
    write_pilot(data)
    output = tmp_path / "test-run"
    arguments = [
        "infer",
        "--cases",
        str(data / "test.jsonl"),
        "--output",
        str(output),
        "--limit",
        "1",
    ]
    assert main(arguments) == 2
    assert "final-evaluation" in capsys.readouterr().err
    assert not output.exists()
    assert main([*arguments, "--final-evaluation"]) == 0


@pytest.mark.parametrize(
    ("temperature", "top_p"),
    [
        (0, 0.9),
        (-1, 0.9),
        (float("nan"), 0.9),
        (float("inf"), 0.9),
        (0.7, 0),
        (0.7, 1.1),
        (0.7, float("nan")),
    ],
)
def test_invalid_sampling_parameters_are_rejected(temperature, top_p):
    with pytest.raises(ValueError, match="sampling"):
        SamplingConfig(temperature, top_p)


def test_sampled_seeds_are_case_stable_and_recorded(tmp_path, monkeypatch):
    class SampleRunner(FakeRunner):
        def generate(self, messages, max_new_tokens, context_limit, *, sampling, seed):
            assert sampling == SamplingConfig()
            assert isinstance(seed, int)
            return super().generate(messages, max_new_tokens, context_limit)

    monkeypatch.setattr(inference, "QwenRunner", SampleRunner)
    cases = build_pilot()["validation"][:2]
    seed_maps = []
    for name, selected, seed in (
        ("forward", cases, 4),
        ("reverse", list(reversed(cases)), 4),
        ("new-seed", cases, 5),
    ):
        output = tmp_path / name
        run_inference(selected, output, sampling=SamplingConfig(), seed=seed)
        metadata = json.loads((output / "run.json").read_text())
        assert metadata["do_sample"] is True
        assert metadata["top_k"] == 0
        assert metadata["seed"] == seed
        details = [
            json.loads(line) for line in (output / "generations.jsonl").read_text().splitlines()
        ]
        seed_maps.append({record["id"]: record["generation_seed"] for record in details})
    assert seed_maps[0] == seed_maps[1]
    assert seed_maps[0] != seed_maps[2]


def test_cli_rejects_sampling_settings_without_opt_in(tmp_path, capsys):
    cases = Path(__file__).resolve().parents[1] / "data/smoke_cases.jsonl"
    output = tmp_path / "run"
    assert (
        main(["infer", "--cases", str(cases), "--output", str(output), "--temperature", "0.8"]) == 2
    )
    assert "require --sample" in capsys.readouterr().err
    assert not output.exists()
