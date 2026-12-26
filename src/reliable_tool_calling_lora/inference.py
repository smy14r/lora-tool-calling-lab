from __future__ import annotations

import hashlib
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, TypedDict

from .evaluation import EvaluationCase, case_to_record
from .pilot import TRAINING_TOOLS
from .tools import JsonObject, require_object, tool_definitions, validate_call

if TYPE_CHECKING:
    from peft import PeftModel
    from transformers import PreTrainedTokenizerBase, Qwen2ForCausalLM

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
SYSTEM_PROMPT = (
    "You select tools; do not execute them. Return exactly one JSON object containing only "
    "name and arguments. name must be an available tool name and arguments must match its schema. "
    'For unsupported or underspecified requests, return {"name": null, "arguments": {}}. '
    "Do not include prose, Markdown fences, XML tags, or multiple calls."
)


class Message(TypedDict):
    role: str
    content: str


class GenerationOptions(TypedDict, total=False):
    do_sample: bool
    num_beams: int
    temperature: float
    top_p: float
    top_k: int


@dataclass(frozen=True)
class GeneratedText:
    raw_output: str
    rendered_prompt: str
    prompt_tokens: int
    generated_token_ids: list[int]
    latency_seconds: float
    stopped_on_eos: bool


@dataclass(frozen=True)
class SamplingConfig:
    temperature: float = 0.7
    top_p: float = 0.9

    def __post_init__(self) -> None:
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("sampling temperature must be finite and positive")
        if not math.isfinite(self.top_p) or not 0 < self.top_p <= 1:
            raise ValueError("sampling top_p must be finite and in (0, 1]")


def _user_content(case: EvaluationCase) -> str:
    tools = json.dumps(tool_definitions(case.available_tools))
    return f"Available tools:\n{tools}\n\nRequest:\n{case.request}"


def build_messages(
    case: EvaluationCase, demonstrations: Sequence[EvaluationCase] = ()
) -> list[Message]:
    messages: list[Message] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for demonstration in demonstrations:
        if demonstration.split != "train" or "lookup_record" in demonstration.available_tools:
            raise ValueError("few-shot demonstrations must come from training data")
        if (
            demonstration.id == case.id
            or demonstration.request.casefold() == case.request.casefold()
        ):
            raise ValueError("an evaluated request cannot be its own demonstration")
        reference = validate_call(demonstration.reference_call, demonstration.available_tools)
        messages.extend(
            [
                {"role": "user", "content": _user_content(demonstration)},
                {"role": "assistant", "content": json.dumps(reference)},
            ]
        )
    messages.append({"role": "user", "content": _user_content(case)})
    return messages


def select_demonstrations(cases: Sequence[EvaluationCase]) -> list[EvaluationCase]:
    labels = (*TRAINING_TOOLS, None)
    selected: dict[str | None, EvaluationCase] = {}
    for case in cases:
        if case.split != "train" or "lookup_record" in case.available_tools:
            raise ValueError("demonstrations require training data without the held-out tool")
        name = validate_call(case.reference_call, case.available_tools)["name"]
        if name is not None and not isinstance(name, str):
            raise ValueError("invalid demonstration tool name")
        if name not in labels:
            raise ValueError("demonstration uses a tool outside the training scope")
        selected.setdefault(name, case)
    if set(selected) != set(labels):
        raise ValueError("training pool must cover four tools and no-call for five demonstrations")
    return [selected[label] for label in labels]


def select_cases(
    cases: Sequence[EvaluationCase],
    limit: int | None,
    demonstrations: Sequence[EvaluationCase] = (),
) -> list[EvaluationCase]:
    demo_ids = {case.id for case in demonstrations}
    demo_requests = {" ".join(case.request.casefold().split()) for case in demonstrations}
    groups: dict[str | None, list[EvaluationCase]] = {}
    for case in cases:
        if case.id in demo_ids or " ".join(case.request.casefold().split()) in demo_requests:
            continue
        name = validate_call(case.reference_call, case.available_tools)["name"]
        if name is not None and not isinstance(name, str):
            raise ValueError("invalid case tool name")
        groups.setdefault(name, []).append(case)
    selected = [
        group[index]
        for index in range(max(map(len, groups.values()), default=0))
        for group in groups.values()
        if index < len(group)
    ]
    if not selected:
        raise ValueError("no evaluation cases remain after excluding demonstrations")
    if limit is not None:
        if limit <= 0 or limit > len(selected):
            raise ValueError(f"limit must be between 1 and {len(selected)}")
        selected = selected[:limit]
    return selected


def check_token_budget(prompt_tokens: int, max_new_tokens: int, context_limit: int) -> None:
    if prompt_tokens <= 0 or max_new_tokens <= 0 or context_limit <= 0:
        raise ValueError("prompt, output, and context token budgets must be positive")
    if prompt_tokens + max_new_tokens > context_limit:
        raise ValueError(
            f"prompt ({prompt_tokens}) plus output budget ({max_new_tokens}) "
            f"exceeds context limit ({context_limit}); no truncation performed"
        )


def _token_ids(value: object) -> list[int]:
    if not isinstance(value, list):
        raise ValueError("generated token ids must be a list")
    tokens: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError("generated token ids must be integers")
        tokens.append(item)
    return tokens


def validate_adapter(adapter: Path, chat_template: str) -> JsonObject:
    from .evaluation import parse_json

    config = require_object(
        parse_json((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    )
    metadata = require_object(
        parse_json((adapter / "training_metadata.json").read_text(encoding="utf-8"))
    )
    if config.get("base_model_name_or_path") != MODEL_ID or metadata.get("model_id") != MODEL_ID:
        raise ValueError("adapter base model does not match the pinned model")
    if config.get("revision") != MODEL_REVISION or metadata.get("model_revision") != MODEL_REVISION:
        raise ValueError("adapter revision does not match the pinned base revision")
    if config.get("peft_type") != "LORA" or config.get("task_type") != "CAUSAL_LM":
        raise ValueError("adapter must be a causal-language-model LoRA adapter")
    if metadata.get("status") != "completed":
        raise ValueError("adapter checkpoint is incomplete")
    if metadata.get("chat_template") != chat_template:
        raise ValueError("adapter chat template does not match the pinned tokenizer")
    if (adapter / "adapter_model.safetensors").stat().st_size == 0:
        raise ValueError("adapter weights are empty")
    return metadata


class QwenRunner:
    def __init__(
        self, device: str, seed: int, *, dtype: str = "auto", adapter: Path | None = None
    ) -> None:
        try:
            import torch
            from transformers import (
                AutoModelForCausalLM,
                AutoTokenizer,
                PreTrainedTokenizerBase,
                Qwen2ForCausalLM,
            )
        except ImportError as error:
            raise RuntimeError(
                'model inference dependencies are missing; install -e ".[dev,inference]"'
            ) from error
        self._torch = torch
        if device == "auto":
            device = (
                "cuda"
                if torch.cuda.is_available()
                else ("mps" if torch.backends.mps.is_available() else "cpu")
            )
        if device not in ("cpu", "cuda", "mps"):
            raise ValueError("device must be auto, cpu, cuda, or mps")
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable")
        if device == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS was requested but is unavailable")
        self.device = device
        torch.manual_seed(seed)
        if dtype not in ("auto", "float32", "float16"):
            raise ValueError("dtype must be auto, float32, or float16")
        torch_dtype = (
            torch.float32
            if dtype == "float32" or (dtype == "auto" and device == "cpu")
            else torch.float16
        )
        self.dtype = str(torch_dtype)
        self.adapter = adapter
        print(f"Loading {MODEL_ID}@{MODEL_REVISION} on {device}.", file=sys.stderr)
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID,
            revision=MODEL_REVISION,
            cache_dir="models/huggingface",
            trust_remote_code=False,
            token=False,
        )
        if not isinstance(tokenizer, PreTrainedTokenizerBase):
            raise ValueError("the model did not provide a supported tokenizer")
        self._tokenizer = tokenizer
        if not isinstance(self._tokenizer.chat_template, str):
            raise ValueError("the model tokenizer must provide a chat template")
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            revision=MODEL_REVISION,
            cache_dir="models/huggingface",
            torch_dtype=torch_dtype,
            trust_remote_code=False,
            use_safetensors=True,
            token=False,
        )
        if not isinstance(model, Qwen2ForCausalLM):
            raise ValueError(
                "the pinned model must use the Qwen2 causal language-model architecture"
            )
        self._model: Qwen2ForCausalLM | PeftModel = model
        module: torch.nn.Module = model
        module.to(device)
        self._model.eval()
        maximum = self._model.config.max_position_embeddings
        if not isinstance(maximum, int) or maximum <= 0:
            raise ValueError("model configuration has no valid context limit")
        self._model_context_limit: int = maximum
        eos = self._model.generation_config.eos_token_id
        self._eos_ids: list[int] = [eos] if isinstance(eos, int) else _token_ids(eos)
        if adapter is not None:
            validate_adapter(adapter, self._tokenizer.chat_template)
            try:
                from peft import PeftModel
            except ImportError as error:
                raise RuntimeError('adapter inference requires the "training" extra') from error
            self._model = PeftModel.from_pretrained(
                model,
                str(adapter),
                is_trainable=False,
                use_safetensors=True,
            )
            self._model.eval()

    @property
    def tokenizer(self) -> PreTrainedTokenizerBase:
        return self._tokenizer

    @property
    def model(self) -> Qwen2ForCausalLM | PeftModel:
        return self._model

    @model.setter
    def model(self, value: Qwen2ForCausalLM | PeftModel) -> None:
        self._model = value

    def metadata(self) -> JsonObject:
        return {
            "device": self.device,
            "dtype": self.dtype,
            "adapter": str(self.adapter) if self.adapter is not None else None,
            "chat_template": self._tokenizer.chat_template,
            "model_context_limit": self._model_context_limit,
            "torch_version": version("torch"),
            "transformers_version": version("transformers"),
            "peft_version": version("peft") if self.adapter is not None else None,
            "peak_cuda_memory_bytes": (
                self._torch.cuda.max_memory_allocated() if self.device == "cuda" else None
            ),
            "current_mps_memory_bytes": (
                self._torch.mps.current_allocated_memory() if self.device == "mps" else None
            ),
        }

    def _synchronize(self) -> None:
        if self.device == "cuda":
            self._torch.cuda.synchronize()
        elif self.device == "mps":
            self._torch.mps.synchronize()

    def generate(
        self,
        messages: list[Message],
        max_new_tokens: int,
        context_limit: int,
        *,
        sampling: SamplingConfig | None = None,
        seed: int | None = None,
    ) -> GeneratedText:
        chat_messages: list[dict[str, str]] = [
            {"role": message["role"], "content": message["content"]} for message in messages
        ]
        prompt = self._tokenizer.apply_chat_template(
            chat_messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        if not isinstance(prompt, str):
            raise ValueError("chat template did not produce text")
        inputs = self._tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=False,
            truncation=False,
        ).to(self.device)
        prompt_tokens = inputs["input_ids"].shape[-1]
        tokenizer_limit = self._tokenizer.model_max_length
        effective_limit = min(context_limit, self._model_context_limit)
        if isinstance(tokenizer_limit, int) and tokenizer_limit > 0:
            effective_limit = min(effective_limit, tokenizer_limit)
        check_token_budget(prompt_tokens, max_new_tokens, effective_limit)
        decoding: GenerationOptions = {"do_sample": False, "num_beams": 1}
        if sampling is not None:
            decoding = {
                "do_sample": True,
                "num_beams": 1,
                "temperature": sampling.temperature,
                "top_p": sampling.top_p,
                "top_k": 0,
            }
            if seed is not None:
                self._torch.manual_seed(seed)
        elif seed is not None:
            raise ValueError("a per-generation seed requires sampling")
        self._synchronize()
        started = perf_counter()
        with self._torch.inference_mode():
            output = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                **decoding,
                pad_token_id=self._tokenizer.pad_token_id,
            )
        self._synchronize()
        latency = perf_counter() - started
        if not isinstance(output, self._torch.Tensor):
            raise ValueError("model generation did not return a token tensor")
        tokens = _token_ids(output[0, prompt_tokens:].tolist())
        raw = self._tokenizer.decode(
            tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        if not isinstance(raw, str):
            raise ValueError("tokenizer did not decode generated text")
        return GeneratedText(
            raw_output=raw,
            rendered_prompt=prompt,
            prompt_tokens=prompt_tokens,
            generated_token_ids=tokens,
            latency_seconds=latency,
            stopped_on_eos=bool(tokens and tokens[-1] in self._eos_ids),
        )


def run_inference(
    cases: Sequence[EvaluationCase],
    output: Path,
    *,
    demonstrations: Sequence[EvaluationCase] = (),
    limit: int | None = None,
    device: str = "auto",
    max_new_tokens: int = 256,
    context_limit: int = 8192,
    seed: int = 0,
    adapter: Path | None = None,
    sampling: SamplingConfig | None = None,
) -> None:
    if max_new_tokens <= 0 or context_limit <= 0:
        raise ValueError("output and context budgets must be positive")
    if adapter is not None and demonstrations:
        raise ValueError("adapter inference uses zero-shot instructions, not demonstrations")
    selected = select_cases(cases, limit, demonstrations)
    messages_by_case = [build_messages(case, demonstrations) for case in selected]
    payload = "".join(json.dumps(case_to_record(case), allow_nan=False) + "\n" for case in selected)
    metadata: JsonObject = {
        "status": "running",
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "mode": "lora" if adapter is not None else ("few-shot" if demonstrations else "zero-shot"),
        "adapter": str(adapter) if adapter is not None else None,
        "adapter_weights_sha256": (
            hashlib.sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
            if adapter is not None
            else None
        ),
        "seed": seed,
        "do_sample": sampling is not None,
        "num_beams": 1,
        "max_new_tokens": max_new_tokens,
        "context_limit": context_limit,
        "selection": "round-robin reference label; file order within label; exclude demonstrations",
        "selected_case_ids": [case.id for case in selected],
        "demonstration_ids": [case.id for case in demonstrations],
        "cases_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "completed_predictions": 0,
    }
    if sampling is not None:
        metadata.update(
            temperature=sampling.temperature,
            top_p=sampling.top_p,
            top_k=0,
            generation_seed_rule="first 8 SHA256 bytes of seed:case_id, big endian, "
            "masked to 63 bits; reset before each sampled request",
        )
    output.mkdir(parents=True, exist_ok=False)
    run_path = output / "run.json"
    run_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    try:
        with (output / "cases.jsonl").open("x", encoding="utf-8", newline="\n") as cases_file:
            cases_file.write(payload)
        runner = (
            QwenRunner(device, seed, adapter=adapter)
            if adapter is not None
            else QwenRunner(device, seed)
        )
        metadata.update(runner.metadata())
        with (
            (output / "predictions.jsonl").open("x", encoding="utf-8") as predictions,
            (output / "generations.jsonl").open("x", encoding="utf-8") as diagnostics,
        ):
            for index, (case, messages) in enumerate(
                zip(selected, messages_by_case, strict=True), 1
            ):
                generation_seed = (
                    int.from_bytes(
                        hashlib.sha256(f"{seed}:{case.id}".encode()).digest()[:8],
                        "big",
                    )
                    & ((1 << 63) - 1)
                    if sampling is not None
                    else None
                )
                generated = (
                    runner.generate(
                        messages,
                        max_new_tokens,
                        context_limit,
                        sampling=sampling,
                        seed=generation_seed,
                    )
                    if sampling is not None
                    else runner.generate(messages, max_new_tokens, context_limit)
                )
                prediction = {"id": case.id, "raw_output": generated.raw_output}
                predictions.write(json.dumps(prediction, allow_nan=False) + "\n")
                predictions.flush()
                detail: JsonObject = {
                    "id": case.id,
                    "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
                    "rendered_prompt": generated.rendered_prompt,
                    "prompt_tokens": generated.prompt_tokens,
                    "output_tokens": len(generated.generated_token_ids),
                    "generated_token_ids": [token for token in generated.generated_token_ids],
                    "latency_seconds": generated.latency_seconds,
                    "stopped_on_eos": generated.stopped_on_eos,
                    "output_limit_reached": (
                        len(generated.generated_token_ids) >= max_new_tokens
                        and not generated.stopped_on_eos
                    ),
                }
                if generation_seed is not None:
                    detail["generation_seed"] = generation_seed
                diagnostics.write(json.dumps(detail, allow_nan=False) + "\n")
                diagnostics.flush()
                metadata["completed_predictions"] = index
                print(f"Generated {index}/{len(selected)}: {case.id}", file=sys.stderr)
        metadata.update(runner.metadata())
        metadata["status"] = "completed"
    except (ValueError, OSError, RuntimeError) as error:
        metadata.update(status="failed", error=str(error))
        raise
    finally:
        run_path.write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
