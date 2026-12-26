from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict

from .evaluation import (
    EvaluationCase,
    case_to_record,
    evaluate_case,
    load_cases,
    load_predictions,
    parse_json,
)
from .inference import SamplingConfig
from .tools import JsonObject, JsonValue, require_number, require_object


class ConsistencyRecord(TypedDict):
    id: str
    family_id: str | None
    requires_tool: bool
    repetitions: int
    success_count: int
    success_by_seed: list[bool]
    mean_success: float
    all_success: bool
    at_least_one_success: bool
    agreement_count: int
    call_agreement: float


def _normalized(value: JsonValue) -> JsonValue:
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {key: _normalized(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_normalized(item) for item in value]
    return value


def _metric(numerator: int, denominator: int) -> JsonObject:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "rate": numerator / denominator if denominator else None,
    }


def summarize_consistency(records: Sequence[ConsistencyRecord]) -> JsonObject:
    if not records:
        raise ValueError("cannot summarize empty consistency records")
    repetitions = records[0]["repetitions"]
    if repetitions <= 0 or any(record["repetitions"] != repetitions for record in records):
        raise ValueError("consistency records must have the same positive repetition count")
    result: JsonObject = {}
    for label, requires_tool in (("execution", True), ("no_call", False)):
        applicable = [record for record in records if record["requires_tool"] is requires_tool]
        count = len(applicable)
        result[label] = {
            "requests": count,
            "mean_per_generation_success": _metric(
                sum(record["success_count"] for record in applicable), count * repetitions
            ),
            "all_generations_success": _metric(
                sum(record["all_success"] for record in applicable), count
            ),
            "at_least_one_success": _metric(
                sum(record["at_least_one_success"] for record in applicable), count
            ),
            "call_agreement": _metric(
                sum(record["agreement_count"] for record in applicable), count * repetitions
            ),
            "success_count_distribution": {
                str(successes): sum(record["success_count"] == successes for record in applicable)
                for successes in range(repetitions + 1)
            },
        }
    return result


_COMPATIBLE_FIELDS = (
    "model_id",
    "model_revision",
    "mode",
    "adapter",
    "adapter_weights_sha256",
    "do_sample",
    "temperature",
    "top_p",
    "top_k",
    "num_beams",
    "max_new_tokens",
    "context_limit",
    "device",
    "dtype",
    "chat_template",
    "torch_version",
    "transformers_version",
    "peft_version",
    "demonstration_ids",
    "generation_seed_rule",
)


def collect_consistency(
    cases: Sequence[EvaluationCase],
    runs: Sequence[Path],
    *,
    repetitions: int = 10,
) -> tuple[list[ConsistencyRecord], JsonObject]:
    if repetitions <= 0 or len(runs) != repetitions:
        raise ValueError(f"consistency evaluation requires exactly {repetitions} runs")
    if len({path.resolve() for path in runs}) != repetitions:
        raise ValueError("consistency run directories must be distinct")
    if not cases or len({case.id for case in cases}) != len(cases):
        raise ValueError("consistency cases must be nonempty with distinct IDs")
    expected = {case.id: case for case in cases}
    signature: JsonObject | None = None
    predictions_by_seed: dict[int, dict[str, str]] = {}
    for run in runs:
        metadata = require_object(parse_json((run / "run.json").read_text(encoding="utf-8")))
        if metadata.get("status") != "completed":
            raise ValueError(f"{run}: sampled run is not completed")
        if any(field not in metadata for field in _COMPATIBLE_FIELDS):
            raise ValueError(f"{run}: missing sampled protocol metadata")
        if (
            metadata["do_sample"] is not True
            or type(metadata["top_k"]) is not int
            or metadata["top_k"] != 0
            or type(metadata["num_beams"]) is not int
            or metadata["num_beams"] != 1
        ):
            raise ValueError(f"{run}: expected sampled decoding with top-k disabled")
        SamplingConfig(require_number(metadata["temperature"]), require_number(metadata["top_p"]))
        current = {field: metadata[field] for field in _COMPATIBLE_FIELDS}
        if signature is not None and current != signature:
            raise ValueError(f"{run}: incompatible sampled protocol")
        signature = current
        seed = metadata.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed in predictions_by_seed:
            raise ValueError(f"{run}: each repetition requires a distinct integer seed")
        saved_cases = load_cases(run / "cases.jsonl")
        if {case.id: case for case in saved_cases} != expected:
            raise ValueError(f"{run}: consistency case contents differ")
        if (
            metadata.get("completed_predictions") != len(cases)
            or metadata.get("selected_case_ids") != [case.id for case in saved_cases]
            or metadata.get("cases_sha256")
            != hashlib.sha256((run / "cases.jsonl").read_bytes()).hexdigest()
        ):
            raise ValueError(f"{run}: inconsistent saved-case/completion metadata")
        predictions_by_seed[seed] = load_predictions(run / "predictions.jsonl", cases)
    seeds = sorted(predictions_by_seed)
    records: list[ConsistencyRecord] = []
    for case in cases:
        evaluations = [evaluate_case(case, predictions_by_seed[seed][case.id]) for seed in seeds]
        requires_tool = case.reference_call["name"] is not None
        field = "execution_success" if requires_tool else "no_call_correct"
        successes = [record[field] is True for record in evaluations]
        calls = Counter(
            json.dumps(
                _normalized(record["parsed_call"]),
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            for record in evaluations
            if record["schema_valid"] is True
        )
        agreement = max(calls.values(), default=0)
        records.append(
            {
                "id": case.id,
                "family_id": case.family_id,
                "requires_tool": requires_tool,
                "repetitions": repetitions,
                "success_count": sum(successes),
                "success_by_seed": successes,
                "mean_success": sum(successes) / repetitions,
                "all_success": all(successes),
                "at_least_one_success": any(successes),
                "agreement_count": agreement,
                "call_agreement": agreement / repetitions,
            }
        )
    payload = "".join(json.dumps(case_to_record(case), allow_nan=False) + "\n" for case in cases)
    result_metadata: JsonObject = {
        "protocol": signature,
        "seeds": [seed for seed in seeds],
        "repetitions": repetitions,
        "runs": [str(run) for run in runs],
        "cases_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "agreement_definition": "largest identical schema-valid call count / repetitions; "
        "normalize object key order and integer-valued floats only; invalid outputs "
        "never count as agreement; no default or argument repair",
    }
    return records, result_metadata


def evaluate_consistency(
    cases: Sequence[EvaluationCase],
    runs: Sequence[Path],
    output: Path,
    *,
    repetitions: int = 10,
) -> None:
    records, metadata = collect_consistency(cases, runs, repetitions=repetitions)
    metrics = summarize_consistency(records)
    payload = "".join(json.dumps(case_to_record(case), allow_nan=False) + "\n" for case in cases)
    output.mkdir(parents=True, exist_ok=False)
    (output / "cases.jsonl").write_text(payload, encoding="utf-8")
    (output / "per_request.jsonl").write_text(
        "".join(json.dumps(record, allow_nan=False) + "\n" for record in records),
        encoding="utf-8",
    )
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
