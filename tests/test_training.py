import json
from dataclasses import replace

import pytest

from reliable_tool_calling_lora.inference import MODEL_ID, MODEL_REVISION, validate_adapter
from reliable_tool_calling_lora.pilot import build_pilot
from reliable_tool_calling_lora.training import (
    TrainingConfig,
    encode_training_case,
    select_checkpoint,
    validate_training_cases,
    validation_score,
)


class CharacterTokenizer:
    eos_token_id = 0
    model_max_length = 10000
    chat_template = "test"

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        text = "".join(f"{message['role']}:{message['content']}\0" for message in messages)
        if add_generation_prompt:
            text += "assistant:"
        return [ord(char) for char in text] if tokenize else text


def test_mask_supervises_only_assistant_json_and_terminator():
    case = build_pilot()["train"][0]
    tokenizer = CharacterTokenizer()
    encoded = encode_training_case(case, tokenizer, 10000)
    supervised = [token for token in encoded["labels"] if token != -100]
    expected = json.dumps(case.reference_call) + "\0"
    assert supervised == [ord(char) for char in expected]
    assert encoded["labels"][: encoded["prompt_tokens"]] == [-100] * encoded["prompt_tokens"]
    assert encoded["input_ids"][-1] == tokenizer.eos_token_id
    changed = replace(case, expected_result={"secret": "must not enter training"})
    assert encode_training_case(changed, tokenizer, 10000) == encoded


def test_training_encoding_rejects_truncation_and_bad_template_prefix():
    case = build_pilot()["train"][0]
    with pytest.raises(ValueError, match="length"):
        encode_training_case(case, CharacterTokenizer(), 10)

    class WrongTemplate(CharacterTokenizer):
        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            tokens = super().apply_chat_template(
                messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt
            )
            return [999, *tokens] if len(messages) == 3 else tokens

    with pytest.raises(ValueError, match="prefix"):
        encode_training_case(case, WrongTemplate(), 10000)


def test_no_call_targets_are_supervised_and_eos_is_required():
    case = next(case for case in build_pilot()["train"] if case.reference_call["name"] is None)
    encoded = encode_training_case(case, CharacterTokenizer(), 10000)
    supervised = "".join(chr(token) for token in encoded["labels"] if token != -100)
    assert supervised == '{"name": null, "arguments": {}}\0'

    class NoTerminator(CharacterTokenizer):
        eos_token_id = 999999

    with pytest.raises(ValueError, match="EOS"):
        encode_training_case(case, NoTerminator(), 10000)


@pytest.mark.parametrize("change", ["split", "family", "request", "call", "held_out"])
def test_training_validation_overlap_and_wrong_partitions_are_rejected(change):
    splits = build_pilot()
    train, validation = splits["train"], splits["validation"]
    if change == "split":
        train[0] = replace(train[0], split="test")
    elif change == "family":
        validation[0] = replace(validation[0], family_id=train[0].family_id)
    elif change == "request":
        validation[0] = replace(validation[0], request=train[0].request.upper())
    elif change == "call":
        validation[0] = replace(
            validation[0],
            reference_call=train[0].reference_call,
            expected_result=train[0].expected_result,
        )
    else:
        train[0] = replace(train[0], available_tools=(*train[0].available_tools, "lookup_record"))
    with pytest.raises(ValueError):
        validate_training_cases(train, validation)


def test_checkpoint_selection_balances_execution_and_abstention_and_keeps_earlier_ties():
    metrics = {
        "execution_success": {"numerator": 32, "denominator": 32, "rate": 1.0},
        "no_call_correct": {"numerator": 0, "denominator": 8, "rate": 0.0},
    }
    assert validation_score(metrics) == 0.5
    better = {
        "execution_success": {"numerator": 30, "denominator": 32, "rate": 30 / 32},
        "no_call_correct": {"numerator": 8, "denominator": 8, "rate": 1.0},
    }
    assert select_checkpoint(validation_score(better), 0.5)
    assert not select_checkpoint(0.5, 0.5)
    with pytest.raises(ValueError, match="both"):
        validation_score(
            {**metrics, "no_call_correct": {"numerator": 0, "denominator": 0, "rate": None}}
        )


@pytest.mark.parametrize(
    "settings",
    [{"epochs": 0}, {"rank": 0}, {"learning_rate": float("nan")}, {"gradient_accumulation": 0}],
)
def test_invalid_training_configuration_fails_before_loading_model(settings):
    with pytest.raises(ValueError):
        TrainingConfig(**settings).validate()


def test_adapter_requires_pinned_base_and_matching_chat_template(tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    config = {
        "base_model_name_or_path": MODEL_ID,
        "revision": MODEL_REVISION,
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
    }
    metadata = {
        "status": "completed",
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "chat_template": "template",
    }
    (adapter / "adapter_config.json").write_text(json.dumps(config))
    (adapter / "training_metadata.json").write_text(json.dumps(metadata))
    (adapter / "adapter_model.safetensors").write_bytes(b"test fixture")
    assert validate_adapter(adapter, "template") == metadata
    with pytest.raises(ValueError, match="template"):
        validate_adapter(adapter, "changed")
    config["revision"] = "main"
    (adapter / "adapter_config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="revision"):
        validate_adapter(adapter, "template")


def test_adapter_inference_rejects_demonstrations_before_loading_model(tmp_path):
    from reliable_tool_calling_lora.inference import run_inference, select_demonstrations

    splits = build_pilot()
    output = tmp_path / "invalid-combination"
    with pytest.raises(ValueError, match="demonstrations"):
        run_inference(
            splits["validation"],
            output,
            adapter=tmp_path / "adapter",
            demonstrations=select_demonstrations(splits["train"]),
        )
    assert not output.exists()


def test_cli_rejects_invalid_training_config_without_creating_run(tmp_path, capsys):
    from reliable_tool_calling_lora.cli import main

    output = tmp_path / "invalid-training"
    assert (
        main(["train-lora", "--data", "data/pilot", "--output", str(output), "--epochs", "0"]) == 2
    )
    assert "positive" in capsys.readouterr().err
    assert not output.exists()


def test_token_weighted_gradient_accumulation_handles_partial_groups():
    torch = pytest.importorskip("torch")
    from reliable_tool_calling_lora.training import train_epoch

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lora_weight = torch.nn.Parameter(torch.tensor(1.0))
            self.base = torch.nn.Parameter(torch.tensor(1.0), requires_grad=False)

        def forward(self, **inputs):
            from types import SimpleNamespace

            supervised = inputs["labels"] != -100
            target = inputs["input_ids"][supervised].float().mean()
            return SimpleNamespace(loss=(self.lora_weight - target) ** 2)

    examples = [
        {"input_ids": [0, 2], "labels": [-100, 2], "prompt_tokens": 1},
        {"input_ids": [0, 4, 4, 4], "labels": [-100, 4, 4, 4], "prompt_tokens": 1},
        {"input_ids": [0, 3], "labels": [-100, 3], "prompt_tokens": 1},
    ]
    model = TinyModel()
    optimizer = torch.optim.SGD([model.lora_weight], lr=0.01)
    summary = train_epoch(
        model,
        examples,
        optimizer,
        device="cpu",
        gradient_accumulation=2,
        seed=0,
        max_grad_norm=100,
        shuffle=False,
    )
    # First group: mean gradient (-2*1 - 6*3)/4=-5, so w=1.05.
    # Last group must not be divided by the configured accumulation count.
    assert model.lora_weight.item() == pytest.approx(1.089, abs=1e-6)
    assert summary["optimizer_steps"] == 2
    assert summary["supervised_tokens"] == 5
    assert summary["gradient_verified"] is True
    assert model.base.item() == 1.0


def test_pilot_training_and_validation_are_supported():
    splits = build_pilot()
    validate_training_cases(splits["train"], splits["validation"])
