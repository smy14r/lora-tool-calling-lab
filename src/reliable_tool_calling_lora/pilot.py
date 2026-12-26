from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import date
from fractions import Fraction
from pathlib import Path

from .evaluation import EvaluationCase, case_to_record, load_cases, parse_json, values_equal
from .tools import JsonObject, JsonValue, execute_call, validate_call

TRAINING_TOOLS = ("convert_length", "add_days", "calculate_total", "filter_catalog")
SPLIT_COUNTS = {"train": 120, "validation": 40, "test": 40, "held_out": 12}
_TEMPLATES = {
    "convert_length": (
        "Convert {value} {source} to {target}.",
        "How many {target} are equivalent to {value} {source}?",
        "A cable measures {value} {source}. Express its length in {target}.",
        "Report the length in {target} for a measurement of {value} {source}.",
        "The measured distance is {value} {source}; change its unit to {target}.",
    ),
    "add_days": (
        "Add {days} days to {start}.",
        "What date results from shifting {start} by {days} days?",
        "A schedule starts on {start}. Move it by {days} days and return the date.",
        "Calculate {start} plus a signed day offset of {days}.",
        "Apply a {days}-day adjustment to the calendar date {start}.",
    ),
    "calculate_total": (
        "Calculate the total for these line items: {items}.",
        "What is the combined price of these purchases: {items}?",
        "An order contains {items}. Return its total cost.",
        "Sum unit price times quantity for each of these entries: {items}.",
        "Determine the payable total from this itemized list: {items}.",
    ),
    "filter_catalog": (
        "List {category} costing at most {maximum}, {ordering}.",
        "Find catalog entries in {category} with price no higher than {maximum}, {ordering}.",
        "Select products categorized as {category} within a price limit of {maximum}, {ordering}.",
        "Which {category} catalog items have price less than or equal to {maximum}, {ordering}?",
        "Return the catalog subset for category {category} "
        "and maximum price {maximum}, {ordering}.",
    ),
    "no_call": (
        "Send an email saying hello to fictional recipient number {number}.",
        "Convert {number} meters to another unit, but I have not specified the target unit.",
        "What is the weather in Synthetic City {number} right now?",
        "Tell me a joke about fictional robot number {number}.",
        "Shift 2025-03-{day:02d} by a number of days, but I have not supplied that number.",
    ),
}


def _inputs(label: str, index: int) -> tuple[dict[str, str | int], JsonObject, JsonValue]:
    if label == "convert_length":
        units = ("mm", "cm", "m", "km")
        source, target = units[index % 4], units[(index + 1) % 4]
        value = Fraction(index * 125, 10)
        factors = {
            "mm": Fraction(1, 1000),
            "cm": Fraction(1, 100),
            "m": Fraction(1),
            "km": Fraction(1000),
        }
        expected = float(round(value * factors[source] / factors[target], 6))
        return (
            {"value": f"{float(value):g}", "source": source, "target": target},
            {"value": float(value), "from_unit": source, "to_unit": target},
            {"value": expected, "unit": target},
        )
    if label == "add_days":
        ordinal = date(2024, 2, 28).toordinal() + index * 7
        start = date.fromordinal(ordinal).isoformat()
        days = (1, -1, 0, 3650, -3650, 7, -7, 30)[index % 8]
        expected_date = date.fromordinal(ordinal + days).isoformat()
        return (
            {"start": start, "days": days},
            {"date": start, "days": days},
            {"date": expected_date},
        )
    if label == "calculate_total":
        items: list[JsonValue] = []
        descriptions: list[str] = []
        total_millis = 0
        for position in range(index % 3 + 1):
            millis = 1005 + index * 100 + position * 250
            quantity = (index + position) % 4 + 1
            items.append({"unit_price": millis / 1000, "quantity": quantity})
            descriptions.append(f"unit price {millis / 1000:.3f}, quantity {quantity}")
            total_millis += millis * quantity
        cents, remainder = divmod(total_millis, 10)
        if remainder > 5 or (remainder == 5 and cents % 2 == 1):
            cents += 1
        return (
            {"items": "; ".join(descriptions)},
            {"items": items},
            {"total": cents / 100},
        )
    if label == "filter_catalog":
        category = "books" if index % 2 == 0 else "electronics"
        maximum = index * 2
        sort_by = "price" if index % 3 == 0 else "id"
        arguments: JsonObject = {"category": category, "max_price": maximum}
        ordering = "using default ordering"
        if index % 3 != 0:
            arguments["sort_by"] = sort_by
            ordering = "sorted by ID"
        candidates = (
            (("book-1", 12.5), ("book-2", 20.0))
            if category == "books"
            else (("gadget-1", 35.0), ("gadget-2", 35.0))
        )
        selected: list[JsonValue] = [
            {"id": identifier, "category": category, "price": price}
            for identifier, price in candidates
            if price <= maximum
        ]
        return (
            {"category": category, "maximum": maximum, "ordering": ordering},
            arguments,
            {"items": selected},
        )
    if label == "no_call":
        return ({"number": index + 1, "day": index % 28 + 1}, {}, None)
    raise ValueError(f"unsupported pilot label: {label}")


def build_pilot() -> dict[str, list[EvaluationCase]]:
    splits: dict[str, list[EvaluationCase]] = {name: [] for name in SPLIT_COUNTS}
    for label, templates in _TEMPLATES.items():
        for family_index, template in enumerate(templates):
            split = "train" if family_index < 3 else ("validation" if family_index == 3 else "test")
            family_id = f"{label}-family-{family_index + 1}"
            for variant in range(8):
                fields, arguments, expected = _inputs(
                    label, variant * len(templates) + family_index
                )
                splits[split].append(
                    EvaluationCase(
                        id=f"{family_id}-{variant + 1}",
                        request=template.format(**fields),
                        available_tools=TRAINING_TOOLS,
                        reference_call={
                            "name": None if label == "no_call" else label,
                            "arguments": arguments,
                        },
                        expected_result=expected,
                        family_id=family_id,
                        split=split,
                    )
                )
    for index, identifier in enumerate(("alpha", "beta", *(f"unknown-{i}" for i in range(10)))):
        record: JsonValue = (
            {"id": identifier, "value": 10 if identifier == "alpha" else 25}
            if identifier in ("alpha", "beta")
            else None
        )
        splits["held_out"].append(
            EvaluationCase(
                id=f"lookup-held-out-{index + 1}",
                request=f"Retrieve the fixed-table record with ID {identifier}.",
                available_tools=(*TRAINING_TOOLS, "lookup_record"),
                reference_call={"name": "lookup_record", "arguments": {"id": identifier}},
                expected_result={"found": record is not None, "record": record},
                family_id="lookup-held-out",
                split="held_out",
            )
        )
    audit_splits(splits)
    return splits


def audit_splits(splits: Mapping[str, Sequence[EvaluationCase]]) -> None:
    if set(splits) != set(SPLIT_COUNTS):
        raise ValueError("pilot requires train, validation, test, and held_out splits")
    ids: set[str] = set()
    requests: set[str] = set()
    families: dict[str, str] = {}
    targets: dict[str, str] = {}
    for split, cases in splits.items():
        if len(cases) != SPLIT_COUNTS[split]:
            raise ValueError(f"{split}: incorrect pilot size")
        counts = Counter(case.reference_call.get("name") for case in cases)
        expected_counts = (
            {"lookup_record": 12}
            if split == "held_out"
            else {name: len(cases) // 5 for name in (*TRAINING_TOOLS, None)}
        )
        if counts != expected_counts:
            raise ValueError(f"{split}: incorrect label composition")
        for case in cases:
            if case.id in ids:
                raise ValueError(f"duplicate case id: {case.id}")
            ids.add(case.id)
            if case.split != split or case.family_id is None:
                raise ValueError(f"{case.id}: missing or mismatched split/family metadata")
            owner = families.setdefault(case.family_id, split)
            if owner != split:
                raise ValueError(f"family leakage: {case.family_id}")
            normalized = " ".join(case.request.casefold().split())
            if normalized in requests:
                raise ValueError(f"duplicate normalized request: {case.id}")
            requests.add(normalized)
            if split != "held_out" and "lookup_record" in case.available_tools:
                raise ValueError(f"{case.id}: held-out tool exposed outside held_out")
            call = validate_call(case.reference_call, case.available_tools)
            if call["name"] is None:
                if case.expected_result is not None:
                    raise ValueError(f"{case.id}: no-call expected result must be null")
            else:
                target = json.dumps(call, sort_keys=True, allow_nan=False)
                target_owner = targets.setdefault(target, split)
                if target_owner != split:
                    raise ValueError(f"reference-call leakage: {case.id}")
                actual = execute_call(call)
                if not values_equal(actual, case.expected_result):
                    raise ValueError(f"{case.id}: independent reference result mismatch")


def _manifest(
    splits: Mapping[str, Sequence[EvaluationCase]], hashes: Mapping[str, str]
) -> JsonObject:
    details: JsonObject = {}
    for split, cases in splits.items():
        counts = Counter(
            "no_call" if case.reference_call["name"] is None else str(case.reference_call["name"])
            for case in cases
        )
        details[split] = {
            "count": len(cases),
            "sha256": hashes[split],
            "family_ids": [
                family
                for family in sorted(
                    {case.family_id for case in cases if case.family_id is not None}
                )
            ],
            "label_counts": dict(counts),
        }
    return {
        "generator_version": 1,
        "source": "locally_generated_synthetic",
        "assignment": "first three wording families per label train; fourth validation; fifth test",
        "reference_method": "rational conversion, calendar ordinals, integer-money half-even, "
        "explicit catalog/table expectations; checked against executor",
        "splits": details,
        "limitations": [
            "Small template-based pilot, not a final benchmark or proof of semantic novelty.",
            "Different wording families can share linguistic structure and task semantics.",
            "No-call labels require manual review of request intent.",
            "Held-out lookup has only two existing records and one request family.",
            "Local split checks cannot rule out base-model pretraining contamination.",
        ],
    }


def write_pilot(output: Path) -> None:
    splits = build_pilot()
    payloads = {
        split: "".join(json.dumps(case_to_record(case), allow_nan=False) + "\n" for case in cases)
        for split, cases in splits.items()
    }
    hashes = {
        split: hashlib.sha256(payload.encode("utf-8")).hexdigest()
        for split, payload in payloads.items()
    }
    manifest = _manifest(splits, hashes)
    output.mkdir(parents=True, exist_ok=False)
    for split, payload in payloads.items():
        with (output / f"{split}.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(payload)
    with (output / "manifest.json").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


def verify_pilot(directory: Path) -> dict[str, list[EvaluationCase]]:
    splits = {split: load_cases(directory / f"{split}.jsonl") for split in SPLIT_COUNTS}
    audit_splits(splits)
    hashes = {
        split: hashlib.sha256((directory / f"{split}.jsonl").read_bytes()).hexdigest()
        for split in splits
    }
    manifest = parse_json((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest != _manifest(splits, hashes):
        raise ValueError("pilot manifest does not match data, metadata, or file hashes")
    return splits
