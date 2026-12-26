from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from .evaluation import EvaluationCase, Metric, case_to_record, load_cases
from .holdout import GROUPS
from .real_data import RetailLine, read_invoices
from .targeted_data import TARGET_GROUPS, partition_targeted, product_key
from .tools import JsonObject, JsonValue, require_object, require_string
from .training import validate_training_cases

INVOICES = {"test": 100, "validation": 20, "train": 120}
WORDINGS = {
    "train": (
        "Calculate the combined cost of this purchase in GBP.",
        "Use the supplied prices and quantities to total this basket.",
        "Please compute the amount payable for these shopping entries.",
        "Tell me the total cost in pounds for these goods.",
    ),
    "validation": (
        "What amount in GBP do these purchase lines add up to?",
        "Please work out the overall cost of the listed merchandise.",
    ),
    "test": (
        "What is the total charge in pounds for the items below?",
        "How much would I owe for the goods shown in this purchase?",
        "Calculate the sum payable in sterling from these item details.",
        "For the following shopping list, determine the total in GBP.",
    ),
}


def objects(value: JsonValue) -> list[JsonObject]:
    if not isinstance(value, list):
        raise ValueError("expected a list of JSON objects")
    return [require_object(item) for item in value]


def observed_inputs(data: Path) -> tuple[list[EvaluationCase], set[str]]:
    paths = [
        *(
            data / "pilot" / f"{split}.jsonl"
            for split in ("train", "validation", "test", "held_out")
        ),
        *(
            data / suite / f"{group}.jsonl"
            for suite in ("stress-v1", "holdout-v1")
            for group in GROUPS
        ),
        data / "smoke_cases.jsonl",
        data / "external-glaive-v1/selected/cases.jsonl",
        *(
            data / "uci-retail-v1/selected" / f"{group}.jsonl"
            for group in ("complete_totals", "missing_prices")
        ),
        *(
            data / "targeted-retail-v1" / f"{name}.jsonl"
            for name in ("train_retail", "validation_retail", "test")
        ),
    ]
    prior = [case for path in paths for case in load_cases(path)]
    uci = require_object(
        require_object(json.loads((data / "uci-retail-v1/selected/manifest.json").read_text()))[
            "audit"
        ]
    )
    targeted = require_object(json.loads((data / "targeted-retail-v1/manifest.json").read_text()))
    blocked = {
        product_key(require_string(item["product"]))
        for entry in (*objects(uci["provenance"]), *objects(targeted["provenance"]))
        for item in objects(entry["purchase_lines"])
    }
    return prior, blocked


def missing_group(index: int) -> str:
    return "missing_prices" if index % 8 in (0, 1, 6, 7) else "missing_quantities"


def paired_guard(
    old: dict[str, dict[str, Metric]], new: dict[str, dict[str, Metric]]
) -> JsonObject:
    checks = (
        ("complete_totals", "execution_success", False),
        ("missing_prices", "no_call_correct", True),
        ("missing_quantities", "no_call_correct", True),
        ("replay", "execution_success", False),
        ("replay", "no_call_correct", False),
    )
    decisions: JsonObject = {}
    for group, field, strict in checks:
        left, right = old[group][field], new[group][field]
        if left["denominator"] <= 0 or left["denominator"] != right["denominator"]:
            raise ValueError("validation guard requires matched, nonempty denominators")
        decisions[f"{group}/{field}"] = (
            right["numerator"] > left["numerator"]
            if strict
            else right["numerator"] >= left["numerator"]
        )
    return {"passed": all(value is True for value in decisions.values()), "checks": decisions}


def partition_balanced(
    eligible: Sequence[list[RetailLine]],
    prior: Sequence[EvaluationCase],
    blocked: set[str],
    *,
    counts: dict[str, int] = INVOICES,
) -> tuple[dict[str, list[EvaluationCase]], list[JsonValue]]:
    if counts["train"] % 8 or counts["test"] % 4:
        raise ValueError("train must be divisible by eight and test by four")
    source, provenance = partition_targeted(eligible, prior, blocked, counts=counts)
    result: dict[str, list[EvaluationCase]] = {}
    for split, cases in source.items():
        selected: list[EvaluationCase] = []
        for case in cases:
            if case.family_id is None:
                raise ValueError("fresh invoice case has no family")
            index = int(case.family_id.rsplit("-", 1)[1])
            group = next(group for group in TARGET_GROUPS if case.id.endswith("-" + group))
            if split == "train" and group not in ("complete_totals", missing_group(index)):
                continue
            request = (
                WORDINGS[split][index % len(WORDINGS[split])]
                + "\n"
                + case.request.split("\n", 1)[1]
            )
            if len(request) > 2000:
                raise ValueError("balanced request exceeds the unchanged case limit")
            selected.append(
                replace(
                    case,
                    id=case.id.replace("targeted-", "balanced-", 1),
                    family_id=case.family_id.replace("targeted-", "balanced-", 1),
                    request=request,
                )
            )
        result[split] = selected
    for value in provenance:
        entry = require_object(value)
        family = require_string(entry["family_id"])
        index = int(family.rsplit("-", 1)[1])
        split = require_string(entry["split"])
        entry["family_id"] = family.replace("targeted-", "balanced-", 1)
        entry["wording"] = WORDINGS[split][index % len(WORDINGS[split])]
        if split == "train":
            entry["groups"] = ["complete_totals", missing_group(index)]
    return result, provenance


def write_balanced(data: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    prior, blocked = observed_inputs(data)
    source = data / "uci-retail-v1/source/Online Retail.xlsx"
    eligible, source_counts = read_invoices(source)
    fresh, provenance = partition_balanced(eligible, prior, blocked)
    combined = {
        split: [*load_cases(data / "pilot" / f"{split}.jsonl"), *fresh[split]]
        for split in ("train", "validation")
    }
    validate_training_cases(combined["train"], combined["validation"])
    payloads = {
        **combined,
        "train_retail": fresh["train"],
        "validation_retail": fresh["validation"],
        "test": fresh["test"],
        **{
            group: [case for case in fresh["test"] if case.id.endswith("-" + group)]
            for group in TARGET_GROUPS
        },
    }
    output.mkdir(parents=True)
    hashes: JsonObject = {}
    for name, cases in payloads.items():
        path = output / f"{name}.jsonl"
        with path.open("x", encoding="utf-8") as stream:
            for case in cases:
                stream.write(json.dumps(case_to_record(case), allow_nan=False) + "\n")
        load_cases(path)
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest: JsonObject = {
        "status": "prepared_before_training",
        "source_xlsx_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "source_audit": dict(source_counts),
        "prior_cases_reviewed": len(prior),
        "observed_products_excluded": len(blocked),
        "cases_sha256": hashes,
        "fresh_invoices": dict(INVOICES),
        "fresh_case_counts": {split: len(cases) for split, cases in fresh.items()},
        "training_cases": len(combined["train"]),
        "validation_cases": len(combined["validation"]),
        "wordings": {split: list(wordings) for split, wordings in WORDINGS.items()},
        "provenance": provenance,
        "rules": [
            "Seed-0 selection; reserve test first, then validation, then training.",
            "Exclude every product observed in either earlier retail experiment.",
            "Fresh invoice rows/products are split-disjoint; complete references are unique.",
            "No fresh request/numeric reference overlaps prior observed cases.",
            "Retail training: 120 complete, 60 missing-price, 60 missing-quantity cases.",
            "Fresh validation: 20 invoice triples; "
            "test: 100 complete plus 50 of each missing type.",
            "Replay only 120 original training and 40 original validation cases.",
            "All fresh wordings are distinct by split and from the earlier targeted experiment.",
            "New source invoices and wording also change: not an isolated causal test of balance.",
        ],
        "limitations": [
            "Real transaction values, authored questions; not customer conversations.",
            "Shared JSON/prose/table representations and task semantics.",
            "Original replay validation is observed diagnostic data, not independent evidence.",
            "Unknown pretraining contamination and customer dependence.",
        ],
    }
    with (output / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
        stream.write("\n")
    with (output / "ATTRIBUTION.md").open("x", encoding="utf-8") as stream:
        stream.write(
            "# UCI Online Retail: balanced-training derivative\n\n"
            "Chen, D. (2015). Online Retail. UCI Machine Learning Repository. "
            "https://doi.org/10.24432/C5BW33\n\n"
            "Source: https://archive.ics.uci.edu/static/public/352/online+retail.zip\n\n"
            "License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).\n\n"
            "Modifications: filtered whole positive-price invoices of 1-5 lines; "
            "removed customer identifiers, dates, countries and invoice identifiers from "
            "derived cases; authored new JSON/prose/table questions and strict tool references; "
            "withheld prices or quantities as null/omitted fields; reserved split-disjoint "
            "invoices and products. Training balances 120 complete and 120 missing-information "
            "retail cases, plus original synthetic replay. Source values are real; questions "
            "are not customer conversations. No endorsement by the source author is implied.\n"
        )
