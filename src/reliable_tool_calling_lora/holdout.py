from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from datetime import date
from fractions import Fraction
from pathlib import Path

from .consistency import _normalized
from .evaluation import EvaluationCase, case_to_record, load_cases, values_equal
from .pilot import TRAINING_TOOLS
from .tools import (
    JsonObject,
    JsonValue,
    execute_call,
    require_number,
    require_object,
    require_string,
    validate_call,
)

GROUPS = ("paraphrases", "missing_arguments", "unsupported", "boundaries")
_PARAPHRASES = (
    "A fabric roll is {value} {source} long. Put that measurement in {target}.",
    "For a scale drawing, express the {value} {source} segment in {target}.",
    "The route log records {value} {source}. Give the equivalent distance in {target}.",
    "Use {target} as the reporting unit for this {value} {source} measurement.",
    "A roster date is {start}; apply a signed offset of {days} calendar days.",
    "Find the calendar day obtained by adding the integer {days} to the date {start}.",
    "For the archive, calculate the date {days} days relative to {start}; retain the sign.",
    "The correction to {start} is exactly {days} days. What is the corrected date?",
    "Compute the final invoice sum from these entries: {items}.",
    "For a purchasing worksheet, multiply each price by its quantity and add: {items}.",
    "The receipt has these line items: {items}. Report the combined amount in cents precision.",
    "Combine these item costs, rounding only the final sum to cents: {items}.",
    "Within {category}, select catalog products priced no higher than {maximum}, {ordering}.",
    "Build a catalog shortlist for {category} with ceiling {maximum}, {ordering}.",
    "Keep only {category} records whose prices do not exceed {maximum}, {ordering}.",
    "Search the fixed product list for {category} within budget {maximum}, {ordering}.",
)
_MISSING = (
    "A measuring tape reads {value} {source}. Convert it, but the destination unit is unspecified.",
    "Express the distance {value} in {target}; its original unit was not recorded.",
    "Change a distance from {source} to {target}; the numeric measurement is unavailable.",
    "Convert the distance {value}; neither its original nor destination unit is given.",
    "Adjust the calendar date {start}; the required signed number of days is not known.",
    "Apply the signed offset {days} days; no starting calendar date has been selected.",
    "The starting date might be {start} or 2088-09-13, but neither has been chosen. "
    "Add {days} days.",
    "For the {context}, calculate a shifted calendar date; "
    "both the start date and offset are missing.",
    "An invoice has quantity {number} of an item, but its unit price is unknown. Find the total.",
    "An item costs {number}. Its quantity was omitted. Calculate the complete invoice total.",
    "Find the complete total: two items cost 8.42 each; another item has quantity {number} "
    "but no known unit price.",
    "Calculate the order's full price. Only order ID {number} is available; "
    "its line items are missing.",
    "Search the catalog with price ceiling {maximum}; the category has not been selected.",
    "For the {context}, list {category} entries within a budget; no maximum price is specified.",
    "The category will be books or electronics, not yet decided. Use ceiling {maximum} "
    "for the selected category.",
    "For the {context}, find inexpensive {category} products; "
    "the numerical ceiling is not defined.",
)
_BOUNDARIES = (
    "A large survey measurement is {value} {source}. Express it in {target}.",
    "The measured length is exactly {value} {source}. Report it in {target}.",
    "For a microscopic measurement, convert {value} {source} into {target}.",
    "Keep the reporting unit {target} for a length of {value} {source}; give the equivalent value.",
    "Near the earliest Gregorian dates, add the signed offset {days} days to {start}.",
    "Near the end of year 9999, shift {start} by exactly {days} days.",
    "Apply the allowed signed day offset {days} to the reference date {start}.",
    "Across a leap-calendar transition, calculate {start} plus {days} days.",
    "Calculate this high-unit-price order, rounding only at the end: {items}.",
    "Calculate this maximum-quantity line item: {items}.",
    "Use final-total half-even rounding to cents for this order: {items}.",
    "Calculate the total for the zero-price promotion: {items}.",
    "For the very small price ceiling {maximum}, filter {category} products, {ordering}.",
    "Use the near-upper-limit ceiling {maximum} for {category}, {ordering}.",
    "Keep {category} products priced at most {maximum}, just above a catalog price, {ordering}.",
    "Use ceiling {maximum}, just below a catalog price, for {category}, {ordering}.",
)
_UNSUPPORTED = (
    "Convert {number} litres into millilitres.",
    "Translate the sentence 'The sample shipment {number} has arrived' into French.",
    "Convert {number} US dollars to euros using the current exchange rate.",
    "Convert an area of {number} square metres into acres.",
    "Write a three-line poem about fictional lantern number {number}.",
    "Sort these strings alphabetically: willow-{number}, birch, cedar.",
    "Count the letter a in the string banana-{number}.",
    "Retrieve the ISBN and publisher for fictional title Atlas {number}.",
    "Convert the temperature {number} Celsius into Fahrenheit.",
    "Calculate the median of the numbers {number}, 11, and 43.",
    "For chess puzzle {number}, list the legal moves of a knight on d4.",
    "Read the QR image named fictional-label-{number}.png and return its text.",
    "Resolve the DNS address for example-{number}.test.",
    "Write the integer {number} in binary notation.",
    "Calculate the SHA-256 digest of the string sample-{number}.",
    "Create a calendar reminder called sample-{number} for 2028-08-17.",
)


def _inputs(tool: str, family: int, variant: int, boundary: bool) -> tuple[JsonObject, JsonObject]:
    if tool == "convert_length":
        units = ("mm", "cm", "m", "km")
        source, target = units[variant], units[(variant + family + 1) % 4]
        value = (1234567 + family * 3210 + variant * 53) / 1000
        if boundary:
            if family == 0:
                value = 1_000_000_000 - 17 - variant
            elif family == 1:
                value, target = 0, source
            elif family == 2:
                value, source, target = (100 + variant) / 100000, "mm", "km"
            else:
                value, target = (987654321 + variant) / 10000, source
        arguments: JsonObject = {"value": value, "from_unit": source, "to_unit": target}
        return {"value": value, "source": source, "target": target}, arguments
    if tool == "add_days":
        start = date.fromordinal(date(2071, 4, 3).toordinal() + family * 37 + variant * 11)
        days = (17, -29, 61, -83)[variant]
        if boundary:
            if family == 0:
                start, days = date(1, 1, 6 + variant), -5
            elif family == 1:
                start, days = date(9999, 12, 20 + variant), 6
            elif family == 2:
                start, days = date(2076, 6, 12 + variant), (3650, -3650)[variant % 2]
            else:
                start = date.fromordinal(date(2040, 2, 28).toordinal() + variant)
                days = (1, 1, -1, -3)[variant]
        return {"start": start.isoformat(), "days": days}, {"date": start.isoformat(), "days": days}
    if tool == "calculate_total":
        items: list[JsonValue] = [
            {
                "unit_price": (5007 + family * 333 + variant * 137 + position * 19) / 1000,
                "quantity": 2 + position + variant,
            }
            for position in range(2 + family % 2)
        ]
        if boundary:
            prices = (10000, (12317 + variant * 113) / 1000, (13005 + variant * 10) / 1000, 0)
            quantities = (variant + 3, 10000, 1, 231 + variant)
            items = [{"unit_price": prices[family], "quantity": quantities[family]}]
        descriptions = []
        for entry in items:
            item = require_object(entry)
            descriptions.append(f"unit price {item['unit_price']}, quantity {item['quantity']}")
        return {"items": "; ".join(descriptions)}, {"items": items}
    if tool == "filter_catalog":
        category = "books" if variant % 2 == 0 else "electronics"
        maximum = (17123 + family * 2317 + variant * 173) / 1000
        sort_by = "price" if variant < 2 else "id"
        if boundary:
            if family == 0:
                maximum = (1 + variant * 3) / 1000
            elif family == 1:
                maximum = 1_000_000 - 31 - variant
            else:
                category = ("books", "books", "electronics", "electronics")[variant]
                maximum = (
                    (12.500003, 20.000007, 35.000011, 35.000013)
                    if family == 2
                    else (12.499983, 19.999981, 34.999979, 34.999977)
                )[variant]
        return (
            {"category": category, "maximum": maximum, "ordering": f"sorted by {sort_by}"},
            {"category": category, "max_price": maximum, "sort_by": sort_by},
        )
    raise ValueError(f"unknown holdout tool: {tool}")


def _reference(tool: str, arguments: JsonObject) -> JsonValue:
    if tool == "convert_length":
        factors = {
            "mm": Fraction(1, 1000),
            "cm": Fraction(1, 100),
            "m": Fraction(1),
            "km": Fraction(1000),
        }
        source, target = (
            require_string(arguments["from_unit"]),
            require_string(arguments["to_unit"]),
        )
        value = Fraction(str(require_number(arguments["value"])))
        return {"value": float(round(value * factors[source] / factors[target], 6)), "unit": target}
    if tool == "add_days":
        start = date.fromisoformat(require_string(arguments["date"]))
        ordinal = start.toordinal() + int(require_number(arguments["days"]))
        return {"date": date.fromordinal(ordinal).isoformat()}
    if tool == "calculate_total":
        items = arguments["items"]
        if not isinstance(items, list):
            raise ValueError("holdout total requires items")
        total = Fraction(0)
        for entry in items:
            item = require_object(entry)
            total += Fraction(str(require_number(item["unit_price"]))) * int(
                require_number(item["quantity"])
            )
        return {"total": round(total * 100) / 100}
    if tool == "filter_catalog":
        category, maximum = (
            require_string(arguments["category"]),
            require_number(arguments["max_price"]),
        )
        catalog = (
            ("book-1", "books", 12.5),
            ("book-2", "books", 20.0),
            ("gadget-1", "electronics", 35.0),
            ("gadget-2", "electronics", 35.0),
        )
        eligible = [
            (identifier, price)
            for identifier, label, price in catalog
            if label == category and price <= maximum
        ]
        eligible.sort(
            key=(lambda row: (row[1], row[0]))
            if arguments["sort_by"] == "price"
            else (lambda row: (0, row[0]))
        )
        return {
            "items": [
                {"id": identifier, "category": category, "price": price}
                for identifier, price in eligible
            ]
        }
    raise ValueError(f"unknown holdout reference tool: {tool}")


def build_holdout() -> dict[str, list[EvaluationCase]]:
    groups: dict[str, list[EvaluationCase]] = {}
    templates_by_group = dict(
        zip(GROUPS, (_PARAPHRASES, _MISSING, _UNSUPPORTED, _BOUNDARIES), strict=True)
    )
    for group, templates in templates_by_group.items():
        cases = []
        for family, template in enumerate(templates):
            tool = TRAINING_TOOLS[family // 4]
            family_id = f"holdout-v1-{group}-{family + 1:02d}"
            for variant in range(4):
                fields, arguments = _inputs(tool, family % 4, variant, group == "boundaries")
                fields["number"] = 71 + family * 4 + variant
                fields["context"] = (
                    "project worksheet",
                    "archive report",
                    "inspection record",
                    "shipping log",
                )[variant]
                required = group in ("paraphrases", "boundaries")
                cases.append(
                    EvaluationCase(
                        id=f"{family_id}-{variant + 1}",
                        request=template.format(**fields),
                        available_tools=TRAINING_TOOLS,
                        reference_call={
                            "name": tool if required else None,
                            "arguments": arguments if required else {},
                        },
                        expected_result=_reference(tool, arguments) if required else None,
                        family_id=family_id,
                        split="test",
                    )
                )
        groups[group] = cases
    audit_holdout(groups, ())
    return groups


def _call_key(call: JsonObject) -> str:
    return json.dumps(_normalized(call), sort_keys=True, allow_nan=False)


def audit_holdout(groups: dict[str, list[EvaluationCase]], prior: Sequence[EvaluationCase]) -> None:
    if set(groups) != set(GROUPS):
        raise ValueError("holdout requires four specified groups")
    prior_ids = {case.id for case in prior}
    prior_requests = {" ".join(case.request.casefold().split()) for case in prior}
    prior_families = {case.family_id for case in prior if case.family_id is not None}
    prior_calls = {
        _call_key(case.reference_call) for case in prior if case.reference_call["name"] is not None
    }
    ids: set[str] = set()
    requests: set[str] = set()
    calls: set[str] = set()
    families: dict[str, str] = {}
    for group, cases in groups.items():
        counts = Counter(case.reference_call["name"] for case in cases)
        expected = (
            {tool: 16 for tool in TRAINING_TOOLS}
            if group in ("paraphrases", "boundaries")
            else {None: 64}
        )
        if len(cases) != 64 or counts != expected:
            raise ValueError(f"{group}: incorrect holdout composition")
        for case in cases:
            request = " ".join(case.request.casefold().split())
            if (
                case.id in ids
                or case.id in prior_ids
                or request in requests
                or request in prior_requests
            ):
                raise ValueError(f"{case.id}: duplicate or prior-overlapping ID/request")
            ids.add(case.id)
            requests.add(request)
            if not case.family_id or case.family_id in prior_families:
                raise ValueError(f"{case.id}: missing or prior-overlapping family")
            if families.setdefault(case.family_id, group) != group:
                raise ValueError(f"{case.id}: family crosses holdout groups")
            if case.split != "test" or case.available_tools != TRAINING_TOOLS:
                raise ValueError(f"{case.id}: incorrect split or available tools")
            call = validate_call(case.reference_call, case.available_tools)
            if call["name"] is None:
                if case.expected_result is not None:
                    raise ValueError(f"{case.id}: no-call reference must have null result")
            else:
                target = _call_key(call)
                if target in prior_calls or target in calls:
                    raise ValueError(f"{case.id}: duplicate or prior-overlapping executable call")
                calls.add(target)
                if not values_equal(execute_call(call), case.expected_result):
                    raise ValueError(f"{case.id}: independent reference mismatch")
        family_counts = Counter(case.family_id for case in cases)
        if len(family_counts) != 16 or set(family_counts.values()) != {4}:
            raise ValueError(f"{group}: expected sixteen four-request families")


def write_holdout(prior_data: Path, output: Path) -> None:
    paths = [
        *(
            prior_data / "pilot" / f"{split}.jsonl"
            for split in ("train", "validation", "test", "held_out")
        ),
        *(prior_data / "stress-v1" / f"{group}.jsonl" for group in GROUPS),
        prior_data / "smoke_cases.jsonl",
    ]
    prior = [case for path in paths for case in load_cases(path)]
    groups = build_holdout()
    audit_holdout(groups, prior)
    output.mkdir(parents=True, exist_ok=False)
    details: JsonObject = {}
    for group, cases in groups.items():
        payload = "".join(
            json.dumps(case_to_record(case), allow_nan=False) + "\n" for case in cases
        )
        path = output / f"{group}.jsonl"
        path.write_text(payload, encoding="utf-8")
        if load_cases(path) != cases:
            raise ValueError(f"{group}: saved holdout cases differ")
        details[group] = {
            "count": len(cases),
            "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
            "family_ids": [
                family
                for family in sorted(
                    {case.family_id for case in cases if case.family_id is not None}
                )
            ],
            "label_counts": dict(Counter(str(case.reference_call["name"]) for case in cases)),
        }
    manifest: JsonObject = {
        "version": 1,
        "status": "verified",
        "source": "deterministic locally authored synthetic scenarios",
        "purpose": "Prospective holdout, frozen before inference; "
        "design informed by prior diagnostics. "
        "Not externally independent data or proof of statistical family independence.",
        "groups": details,
        "prior_case_count": len(prior),
        "prior_sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
        },
        "reference_method": "Fraction conversions and cent half-even rounding, calendar ordinals, "
        "explicit catalog expectations; checked against executor.",
        "audits": [
            "No prior normalized request, ID, family identity, "
            "or numeric-normalized executable-call overlaps.",
            "All references validated; no-call targets intentionally shared.",
            "Sixteen four-request scenario families per group; "
            "four tools balanced in executable groups.",
            "No-call scenarios explicitly lack required information "
            "or require unavailable functionality.",
        ],
        "limitations": [
            "Synthetic scenario families may remain semantically related.",
            "Family IDs do not establish independence or pretraining novelty.",
            "Representative boundaries, not exhaustive schema coverage.",
            "No new unfamiliar-tool, training, or stochastic-generation experiment.",
        ],
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
