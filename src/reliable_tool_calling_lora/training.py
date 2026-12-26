from __future__ import annotations

import hashlib
import json
import math
import random
import shutil
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Protocol, TypedDict

from .evaluation import (
    EvaluationCase,
    Metric,
    case_to_record,
    evaluate_case,
    load_cases,
    load_predictions,
    summarize,
)
from .inference import (
    MODEL_ID,
    MODEL_REVISION,
    QwenRunner,
    build_messages,
    run_inference,
    select_cases,
)
from .pilot import TRAINING_TOOLS
from .tools import JsonObject, JsonValue, validate_call

if TYPE_CHECKING:
    import torch


class ChatTokenizer(Protocol):
    eos_token_id: int | None
    model_max_length: int

    def apply_chat_template(
        self, messages: list[dict[str, str]], /, *, tokenize: bool, add_generation_prompt: bool
    ) -> object: ...


class EncodedCase(TypedDict):
    input_ids: list[int]
    labels: list[int]
    prompt_tokens: int


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 1
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.05
    learning_rate: float = 1e-4
    gradient_accumulation: int = 8
    max_sequence_length: int = 2048
    seed: int = 0

    def validate(self) -> None:
        if (
            min(
                self.epochs,
                self.rank,
                self.alpha,
                self.gradient_accumulation,
                self.max_sequence_length,
            )
            <= 0
        ):
            raise ValueError(
                "epochs, rank, alpha, accumulation, and sequence length must be positive"
            )
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning rate must be finite and positive")
        if not math.isfinite(self.dropout) or not 0 <= self.dropout < 1:
            raise ValueError("dropout must be finite and in [0, 1)")


def _tokens(value: object) -> list[int]:
    if not isinstance(value, list) or not all(type(token) is int for token in value):
        raise ValueError("chat tokenizer must return a flat list of integer token IDs")
    return [int(token) for token in value]


def encode_training_case(
    case: EvaluationCase, tokenizer: ChatTokenizer, max_length: int
) -> EncodedCase:
    messages = [
        dict(role=message["role"], content=message["content"]) for message in build_messages(case)
    ]
    reference = validate_call(case.reference_call, case.available_tools)
    prefix = _tokens(
        tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
        )
    )
    full = _tokens(
        tokenizer.apply_chat_template(
            [*messages, {"role": "assistant", "content": json.dumps(reference)}],
            tokenize=True,
            add_generation_prompt=False,
        )
    )
    if not prefix or full[: len(prefix)] != prefix:
        raise ValueError(f"{case.id}: assistant response does not preserve the inference prefix")
    eos = tokenizer.eos_token_id
    if eos is None or eos not in full[len(prefix) :]:
        raise ValueError(f"{case.id}: assistant response must include its EOS terminator")
    # Qwen adds a newline after the response terminator; do not supervise that suffix.
    end = max(index for index, token in enumerate(full) if token == eos)
    full = full[: end + 1]
    if len(full) > min(max_length, tokenizer.model_max_length):
        raise ValueError(f"{case.id}: sequence length exceeds limit; no truncation performed")
    labels = [-100] * len(prefix) + full[len(prefix) :]
    if not any(token != -100 for token in labels[:-1]):
        raise ValueError(f"{case.id}: no assistant content tokens are supervised")
    return {"input_ids": full, "labels": labels, "prompt_tokens": len(prefix)}


def validate_training_cases(
    training: Sequence[EvaluationCase], validation: Sequence[EvaluationCase]
) -> None:
    owners: dict[str, str] = {}
    ids: set[str] = set()
    requests: set[str] = set()
    targets: dict[str, str] = {}
    for split, cases in (("train", training), ("validation", validation)):
        if not cases:
            raise ValueError(f"{split} data is empty")
        labels: set[str | None] = set()
        for case in cases:
            if case.split != split or case.family_id is None:
                raise ValueError(f"{case.id}: expected grouped {split} data")
            if "lookup_record" in case.available_tools:
                raise ValueError(f"{case.id}: held-out tool cannot enter training or validation")
            if case.id in ids:
                raise ValueError(f"duplicate case id: {case.id}")
            ids.add(case.id)
            request = " ".join(case.request.casefold().split())
            if request in requests:
                raise ValueError(f"duplicate training/validation request: {case.id}")
            requests.add(request)
            if owners.setdefault(case.family_id, split) != split:
                raise ValueError(f"family crosses training/validation: {case.family_id}")
            call = validate_call(case.reference_call, case.available_tools)
            name = call["name"]
            if name is not None and not isinstance(name, str):
                raise ValueError("reference tool name must be a string or null")
            labels.add(name)
            if name is not None:
                target = json.dumps(call, sort_keys=True)
                if targets.setdefault(target, split) != split:
                    raise ValueError(f"reference call crosses training/validation: {case.id}")
        if labels != set((*TRAINING_TOOLS, None)):
            raise ValueError(f"{split} data must include four training tools and no-call cases")


def validation_score(metrics: Mapping[str, Metric]) -> float:
    execution = metrics["execution_success"]["rate"]
    abstention = metrics["no_call_correct"]["rate"]
    if execution is None or abstention is None:
        raise ValueError("checkpoint selection requires both tool and no-call validation cases")
    return (execution + abstention) / 2


def select_checkpoint(score: float, best_score: float | None) -> bool:
    return best_score is None or score > best_score


def train_epoch(
    model: torch.nn.Module,
    examples: Sequence[EncodedCase],
    optimizer: torch.optim.Optimizer,
    *,
    device: str,
    gradient_accumulation: int,
    seed: int,
    max_grad_norm: float = 1.0,
    shuffle: bool = True,
) -> JsonObject:
    import torch

    if not examples or gradient_accumulation <= 0:
        raise ValueError("training requires examples and positive accumulation")
    order = list(examples)
    if shuffle:
        random.Random(seed).shuffle(order)
    model.train()
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("model has no trainable parameters")
    token_count = 0
    weighted_loss = 0.0
    steps = 0
    verified = False
    for offset in range(0, len(order), gradient_accumulation):
        group = order[offset : offset + gradient_accumulation]
        counts = [sum(token != -100 for token in example["labels"][1:]) for example in group]
        if not all(counts):
            raise ValueError("each example must have nonzero supervised next-token targets")
        total = sum(counts)
        optimizer.zero_grad(set_to_none=True)
        for example, count in zip(group, counts, strict=True):
            ids = torch.tensor([example["input_ids"]], dtype=torch.long, device=device)
            labels = torch.tensor([example["labels"]], dtype=torch.long, device=device)
            output = model(
                input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels, use_cache=False
            )
            loss = output.loss
            if (
                not isinstance(loss, torch.Tensor)
                or loss.numel() != 1
                or not torch.isfinite(loss).item()
            ):
                raise RuntimeError("training loss must be a finite scalar tensor")
            weighted_loss += float(loss.detach().item()) * count
            token_count += count
            (loss * (count / total)).backward()
        gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
        if any(
            parameter.grad is not None
            for parameter in model.parameters()
            if not parameter.requires_grad
        ):
            raise RuntimeError("a frozen base parameter acquired a gradient")
        if not gradients or not all(
            torch.isfinite(gradient).all().item() for gradient in gradients
        ):
            raise RuntimeError("adapter gradients are missing or non-finite")
        if not verified:
            if not any(torch.count_nonzero(gradient).item() for gradient in gradients):
                raise RuntimeError("adapter gradients are all zero")
            verified = True
        torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm, error_if_nonfinite=True)
        optimizer.step()
        steps += 1
        print(
            f"Training optimizer step {steps}; "
            f"examples {min(offset + len(group), len(order))}/{len(order)}",
            file=sys.stderr,
        )
    optimizer.zero_grad(set_to_none=True)
    return {
        "loss": weighted_loss / token_count,
        "supervised_tokens": token_count,
        "optimizer_steps": steps,
        "gradient_verified": verified,
    }


def _write_json(path: Path, value: JsonObject) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_cases(path: Path, cases: Sequence[EvaluationCase]) -> str:
    payload = "".join(json.dumps(case_to_record(case), allow_nan=False) + "\n" for case in cases)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(payload)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def run_training(
    data: Path,
    output: Path,
    *,
    config: TrainingConfig = TrainingConfig(),
    device: str = "auto",
    train_limit: int | None = None,
) -> None:
    config.validate()
    training = load_cases(data / "train.jsonl")
    validation = load_cases(data / "validation.jsonl")
    validate_training_cases(training, validation)
    training = select_cases(training, train_limit)
    if len({case.reference_call["name"] for case in training}) != 5:
        raise ValueError("training subset must retain all four tools and no-call cases")
    try:
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
    except ImportError as error:
        raise RuntimeError('LoRA training requires installation of the "training" extra') from error
    metadata: JsonObject = {
        "status": "running",
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "config": {key: value for key, value in asdict(config).items()},
        "selection_metric": "mean(execution_success, no_call_accuracy); earliest epoch wins ties",
        "target_modules": ["q_proj", "v_proj"],
        "micro_batch_size": 1,
        "optimizer": "AdamW",
        "weight_decay": 0.0,
        "max_grad_norm": 1.0,
        "training_dtype": "float32",
        "training_cases": len(training),
        "validation_cases": len(validation),
        "peft_version": version("peft"),
        "accelerate_version": version("accelerate"),
    }
    output.mkdir(parents=True, exist_ok=False)
    metadata_path = output / "training.json"
    _write_json(metadata_path, metadata)
    started = perf_counter()
    try:
        metadata["training_sha256"] = _write_cases(output / "train.jsonl", training)
        metadata["validation_sha256"] = _write_cases(output / "validation.jsonl", validation)
        runner = QwenRunner(device, config.seed, dtype="float32")
        metadata.update(runner.metadata())
        metadata["peft_version"] = version("peft")
        context_limit = runner.metadata()["model_context_limit"]
        if not isinstance(context_limit, int):
            raise ValueError("model context limit must be an integer")
        encoded = [
            encode_training_case(
                case, runner.tokenizer, min(config.max_sequence_length, context_limit)
            )
            for case in training
        ]
        _write_json(
            output / "tokenization.json",
            {
                "examples": [
                    {
                        "id": case.id,
                        "prompt_tokens": example["prompt_tokens"],
                        "sequence_tokens": len(example["input_ids"]),
                        "supervised_tokens": sum(token != -100 for token in example["labels"]),
                    }
                    for case, example in zip(training, encoded, strict=True)
                ]
            },
        )
        lora_config = LoraConfig(
            r=config.rank,
            lora_alpha=config.alpha,
            lora_dropout=config.dropout,
            target_modules=["q_proj", "v_proj"],
            bias="none",
            task_type="CAUSAL_LM",
            base_model_name_or_path=MODEL_ID,
            revision=MODEL_REVISION,
        )
        adapted = get_peft_model(runner.model, lora_config)
        if not isinstance(adapted, PeftModel):
            raise RuntimeError("LoRA wrapping did not produce a PEFT model")
        trainable = [
            (name, parameter)
            for name, parameter in adapted.named_parameters()
            if parameter.requires_grad
        ]
        if not trainable or any("lora_" not in name for name, _ in trainable):
            raise RuntimeError("only LoRA adapter parameters may be trainable")
        metadata["trainable_parameters"] = sum(parameter.numel() for _, parameter in trainable)
        metadata["total_parameters"] = sum(parameter.numel() for parameter in adapted.parameters())
        optimizer = torch.optim.AdamW(
            [parameter for _, parameter in trainable],
            lr=config.learning_rate,
            weight_decay=0.0,
        )
        best_score: float | None = None
        history: list[JsonValue] = []
        for epoch in range(1, config.epochs + 1):
            epoch_start = perf_counter()
            summary = train_epoch(
                adapted,
                encoded,
                optimizer,
                device=runner.device,
                gradient_accumulation=config.gradient_accumulation,
                seed=config.seed + epoch - 1,
            )
            checkpoint = output / f"epoch-{epoch}"
            checkpoint.mkdir()
            adapted.save_pretrained(str(checkpoint), safe_serialization=True)
            runner.tokenizer.save_pretrained(str(checkpoint))
            checkpoint_metadata: JsonObject = {
                **metadata,
                "status": "completed",
                "epoch": epoch,
                "chat_template": runner.tokenizer.chat_template,
            }
            _write_json(checkpoint / "training_metadata.json", checkpoint_metadata)
            # Validate by reloading the saved adapter, using the same inference dtype as baselines.
            validation_run = output / f"validation-epoch-{epoch}"
            run_inference(
                validation,
                validation_run,
                device=runner.device,
                seed=config.seed,
                adapter=checkpoint,
            )
            selected_validation = load_cases(validation_run / "cases.jsonl")
            predictions = load_predictions(
                validation_run / "predictions.jsonl", selected_validation
            )
            records = [evaluate_case(case, predictions[case.id]) for case in selected_validation]
            metrics = summarize(records)
            score = validation_score(metrics)
            _write_json(
                validation_run / "metrics.json",
                {
                    name: {
                        "numerator": metric["numerator"],
                        "denominator": metric["denominator"],
                        "rate": metric["rate"],
                    }
                    for name, metric in metrics.items()
                },
            )
            (validation_run / "results.jsonl").write_text(
                "".join(json.dumps(record, allow_nan=False) + "\n" for record in records),
                encoding="utf-8",
            )
            if select_checkpoint(score, best_score):
                best_score = score
                metadata["best_epoch"] = epoch
                metadata["best_checkpoint"] = str(checkpoint)
                metadata["best_validation_score"] = score
            history.append(
                {
                    "epoch": epoch,
                    **summary,
                    "validation_score": score,
                    "duration_seconds": perf_counter() - epoch_start,
                }
            )
            metadata["history"] = history
            metadata.update(runner.metadata())
            metadata["peft_version"] = version("peft")
            _write_json(metadata_path, metadata)
        best = metadata["best_checkpoint"]
        if not isinstance(best, str):
            raise RuntimeError("no validated adapter checkpoint was selected")
        shutil.copytree(best, output / "adapter")
        metadata["adapter"] = str(output / "adapter")
        metadata["status"] = "completed"
    except (ValueError, OSError, RuntimeError) as error:
        metadata.update(status="failed", error=str(error))
        raise
    finally:
        metadata["duration_seconds"] = perf_counter() - started
        _write_json(metadata_path, metadata)
