from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .consistency import ConsistencyRecord, collect_consistency
from .evaluation import EvaluationCase, case_to_record, evaluate_case, load_predictions
from .tools import JsonObject


@dataclass(frozen=True)
class FamilyObservation:
    id: str
    family_id: str | None
    numerator: int
    denominator: int


def _percentile(values: list[float], probability: float) -> float:
    position = (len(values) - 1) * probability
    index = int(position)
    fraction = position - index
    return values[index] + fraction * (values[min(index + 1, len(values) - 1)] - values[index])


def bootstrap_families(
    observations: Sequence[FamilyObservation], *, resamples: int = 10000, seed: int = 0
) -> JsonObject:
    if resamples <= 0:
        raise ValueError("bootstrap resamples must be positive")
    grouped: dict[str, list[FamilyObservation]] = {}
    seen: set[str] = set()
    for observation in observations:
        if not observation.family_id:
            raise ValueError(f"{observation.id}: family_id is required for uncertainty analysis")
        if observation.id in seen:
            raise ValueError(f"duplicate uncertainty request: {observation.id}")
        seen.add(observation.id)
        if (
            observation.denominator <= 0
            or observation.numerator < 0
            or observation.numerator > observation.denominator
        ):
            raise ValueError(f"{observation.id}: invalid uncertainty success counts")
        grouped.setdefault(observation.family_id, []).append(observation)
    totals = [
        (sum(row.numerator for row in grouped[name]), sum(row.denominator for row in grouped[name]))
        for name in sorted(grouped)
    ]
    numerator = sum(row.numerator for row in observations)
    denominator = sum(row.denominator for row in observations)
    result: JsonObject = {
        "numerator": numerator,
        "denominator": denominator,
        "point_estimate": numerator / denominator if denominator else None,
        "requests": len(observations),
        "family_count": len(grouped),
        "families": {
            name: {
                "requests": len(grouped[name]),
                "numerator": sum(row.numerator for row in grouped[name]),
                "denominator": sum(row.denominator for row in grouped[name]),
            }
            for name in sorted(grouped)
        },
        "lower": None,
        "upper": None,
        "status": "not_applicable",
    }
    if not totals:
        return result
    if len(totals) < 2:
        result.update(
            status="insufficient_families",
            warning="One observed family cannot estimate between-family uncertainty.",
        )
        return result
    if len({successes / count for successes, count in totals}) == 1:
        result.update(
            status="degenerate",
            warning="Observed family rates are identical; resampling cannot reveal unseen "
            "errors or establish certainty. No informative interval is reported.",
        )
        return result
    rng = random.Random(seed)
    rates = []
    for _ in range(resamples):
        selected = [rng.choice(totals) for _ in totals]
        rates.append(sum(row[0] for row in selected) / sum(row[1] for row in selected))
    rates.sort()
    result.update(
        status="estimated",
        lower=_percentile(rates, 0.025),
        upper=_percentile(rates, 0.975),
        warning="Exploratory empirical family-resampling interval, not a robust population "
        "confidence bound; few families and family dependence limit interpretation.",
    )
    return result


def summarize_greedy_uncertainty(
    cases: Sequence[EvaluationCase], predictions: Mapping[str, str]
) -> JsonObject:
    populations: dict[str, list[FamilyObservation]] = {"execution": [], "no_call": []}
    for case in cases:
        record = evaluate_case(case, predictions[case.id])
        requires_tool = case.reference_call["name"] is not None
        label = "execution" if requires_tool else "no_call"
        success = record["execution_success"] if requires_tool else record["no_call_correct"]
        populations[label].append(
            FamilyObservation(case.id, case.family_id, int(success is True), 1)
        )
    return {
        label: {"success": bootstrap_families(observations)}
        for label, observations in populations.items()
    }


def summarize_sampled_uncertainty(records: Sequence[ConsistencyRecord]) -> JsonObject:
    result: JsonObject = {}
    for label, required in (("execution", True), ("no_call", False)):
        applicable = [record for record in records if record["requires_tool"] is required]
        counts = {
            "mean_per_generation_success": [
                (record["success_count"], record["repetitions"]) for record in applicable
            ],
            "all_generations_success": [(int(record["all_success"]), 1) for record in applicable],
            "at_least_one_success": [
                (int(record["at_least_one_success"]), 1) for record in applicable
            ],
            "call_agreement": [
                (record["agreement_count"], record["repetitions"]) for record in applicable
            ],
        }
        result[label] = {
            metric: bootstrap_families(
                [
                    FamilyObservation(record["id"], record["family_id"], numerator, denominator)
                    for record, (numerator, denominator) in zip(applicable, values, strict=True)
                ]
            )
            for metric, values in counts.items()
        }
    return result


def evaluate_uncertainty(
    cases: Sequence[EvaluationCase],
    output: Path,
    *,
    predictions: Path | None = None,
    runs: Sequence[Path] = (),
) -> None:
    if (predictions is None and not runs) or (predictions is not None and runs):
        raise ValueError("provide either predictions or ten sampled runs")
    paths = (
        [predictions]
        if predictions is not None
        else [
            run / name for run in runs for name in ("run.json", "cases.jsonl", "predictions.jsonl")
        ]
    )
    input_hashes: JsonObject = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
    }
    protocol: JsonObject | None = None
    if predictions is not None:
        metrics = summarize_greedy_uncertainty(cases, load_predictions(predictions, cases))
    else:
        records, protocol = collect_consistency(cases, runs)
        metrics = summarize_sampled_uncertainty(records)
    if input_hashes != {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}:
        raise ValueError("uncertainty inputs changed during analysis")
    payload = "".join(json.dumps(case_to_record(case), allow_nan=False) + "\n" for case in cases)
    metadata: JsonObject = {
        "status": "completed",
        "mode": "sampled" if predictions is None else "provided-predictions",
        "method": "family-cluster percentile bootstrap; ratio of resampled success totals "
        "to resampled applicable totals; linearly interpolated quantiles",
        "confidence_level": 0.95,
        "resamples": 10000,
        "seed": 0,
        "resampling_unit": "family_id; all requests and their generations stay together",
        "interpretation": "Exploratory, conditional on observed cases and fixed model/adapter; "
        "not independent confirmation or training-seed uncertainty.",
        "cases_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "input_sha256": input_hashes,
        "sampled_protocol": protocol,
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "cases.jsonl").write_text(payload, encoding="utf-8")
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
