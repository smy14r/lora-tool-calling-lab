from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path

from .evaluation import EvaluationCase, case_to_record, load_cases, values_equal
from .external import AVAILABLE_TOOLS
from .holdout import GROUPS
from .real_data import RetailLine, read_invoices
from .tools import JsonObject, JsonValue
from .training import validate_training_cases

TARGET_GROUPS = ("complete_totals", "missing_prices", "missing_quantities")
INVOICE_COUNTS = {"test": 100, "validation": 20, "train": 80}
WORDINGS = {
    "train": (
        "Work out the amount due for this basket in GBP.",
        "Please total these purchases in pounds using the listed costs and counts.",
        "Find the combined price of the shopping lines below.",
        "How much is the entire order in GBP?",
    ),
    "validation": (
        "Determine the bill for these entries in sterling.",
        "Sum the cost of everything shown here.",
    ),
    "test": (
        "At checkout, what should I pay for the following goods in pounds?",
        "Give me the complete purchase amount from the entries below.",
        "Can you figure out the bill in GBP for this order?",
        "What's the grand total for the merchandise listed here?",
    ),
}


def product_key(text: str) -> str:
    return " ".join(text.casefold().split())


def targeted_case(
    lines: Sequence[RetailLine], split: str, index: int, group: str
) -> EvaluationCase:
    if split not in WORDINGS or group not in TARGET_GROUPS:
        raise ValueError("unknown targeted split or group")
    family = f"targeted-{split}-invoice-{index:03d}"
    display: list[JsonObject] = [
        {"product": line.description, "quantity": line.quantity, "unit_price": line.unit_price}
        for line in lines
    ]
    hidden = {"missing_prices": "unit_price", "missing_quantities": "quantity"}.get(group)
    if hidden is not None:
        for item in display:
            if index % 2:
                item[hidden] = None
            else:
                del item[hidden]

    def shown(value: JsonValue) -> str:
        return "not supplied" if value is None else str(value)

    style = index % 3
    if style == 0:
        body = "Purchase entries: " + json.dumps(display)
    elif style == 1:
        body = "\n".join(
            f"{item['product']}: units={shown(item.get('quantity'))}; "
            f"unit cost in GBP={shown(item.get('unit_price'))}."
            for item in display
        )
    else:
        body = "Product | Units | Unit cost GBP\n" + "\n".join(
            f"{item['product']} | {shown(item.get('quantity'))} | {shown(item.get('unit_price'))}"
            for item in display
        )
    request = WORDINGS[split][index % len(WORDINGS[split])] + "\n" + body
    if len(request) > 2000:
        raise ValueError("targeted request exceeds the unchanged case limit")
    call: JsonObject = {"name": None, "arguments": {}}
    result: JsonValue = None
    if hidden is None:
        items: list[JsonValue] = [
            {"unit_price": line.unit_price, "quantity": line.quantity} for line in lines
        ]
        call = {"name": "calculate_total", "arguments": {"items": items}}
        total = sum((Fraction(str(line.unit_price)) * line.quantity for line in lines), Fraction(0))
        result = {"total": float(Fraction(round(total * 100), 100))}
    return EvaluationCase(
        f"{family}-{group}", request, AVAILABLE_TOOLS, call, result, family, split
    )


def partition_targeted(
    eligible: Sequence[list[RetailLine]],
    prior: Sequence[EvaluationCase],
    observed_products: set[str],
    *,
    counts: Mapping[str, int] = INVOICE_COUNTS,
) -> tuple[dict[str, list[EvaluationCase]], list[JsonValue]]:
    if set(counts) != set(INVOICE_COUNTS) or any(count <= 0 for count in counts.values()):
        raise ValueError("positive train, validation and test invoice counts are required")
    if counts["test"] % 2:
        raise ValueError(
            "test invoice count must be even for balanced missing-price/quantity cases"
        )
    shuffled = list(eligible)
    random.Random(0).shuffle(shuffled)
    used_rows: set[int] = set()
    products: dict[str, str] = {}
    requests = {product_key(case.request) for case in prior}
    calls = [case.reference_call for case in prior if case.reference_call["name"] is not None]
    splits: dict[str, list[EvaluationCase]] = {}
    provenance: list[JsonValue] = []
    for split in ("test", "validation", "train"):
        cases: list[EvaluationCase] = []
        selected = 0
        for lines in shuffled:
            row_ids = {line.row for line in lines}
            keys = {product_key(line.description) for line in lines}
            if (
                row_ids & used_rows
                or keys & observed_products
                or any(key in products and products[key] != split for key in keys)
            ):
                continue
            complete = targeted_case(lines, split, selected, "complete_totals")
            if any(values_equal(complete.reference_call, call) for call in calls):
                continue
            # Balance missing types against null/omitted values and all test wordings.
            groups = (
                (
                    "complete_totals",
                    "missing_prices" if selected % 8 in (0, 1, 6, 7) else "missing_quantities",
                )
                if split == "test"
                else TARGET_GROUPS
            )
            pair = [targeted_case(lines, split, selected, group) for group in groups]
            normalized = [product_key(case.request) for case in pair]
            if any(request in requests for request in normalized):
                continue
            cases.extend(pair)
            used_rows.update(row_ids)
            for key in keys:
                products[key] = split
            requests.update(normalized)
            calls.append(complete.reference_call)
            provenance.append(
                {
                    "split": split,
                    "family_id": complete.family_id,
                    "source_xlsx_rows": [line.row for line in lines],
                    "wording": WORDINGS[split][selected % len(WORDINGS[split])],
                    "representation": ("json", "prose", "table")[selected % 3],
                    "missing_representation": "null" if selected % 2 else "omitted",
                    "groups": list(groups),
                    "purchase_lines": [
                        {
                            "product": line.description,
                            "quantity": line.quantity,
                            "unit_price": line.unit_price,
                        }
                        for line in lines
                    ],
                }
            )
            selected += 1
            if selected == counts[split]:
                break
        if selected != counts[split]:
            raise ValueError(f"only {selected} eligible {split} invoices; need {counts[split]}")
        splits[split] = cases
    return splits, provenance


def write_targeted(data: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    source = data / "uci-retail-v1/source/Online Retail.xlsx"
    observed: JsonValue = json.loads(
        (data / "uci-retail-v1/selected/manifest.json").read_text(encoding="utf-8")
    )
    from .tools import require_object, require_string

    entries = require_object(require_object(observed)["audit"])["provenance"]
    if not isinstance(entries, list):
        raise ValueError("observed UCI provenance must be a list")
    blocked: set[str] = set()
    for entry in entries:
        items = require_object(entry)["purchase_lines"]
        if not isinstance(items, list):
            raise ValueError("observed purchase lines must be a list")
        blocked.update(
            product_key(require_string(require_object(item)["product"])) for item in items
        )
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
    ]
    prior = [case for path in paths for case in load_cases(path)]
    eligible, source_counts = read_invoices(source)
    fresh, provenance = partition_targeted(eligible, prior, blocked)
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
        "status": "verified_before_training",
        "source_xlsx_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "selection_seed": 0,
        "source_audit": dict(source_counts),
        "prior_cases_reviewed": len(prior),
        "observed_products_excluded": len(blocked),
        "cases_sha256": hashes,
        "fresh_invoices": dict(INVOICE_COUNTS),
        "fresh_case_counts": {split: len(cases) for split, cases in fresh.items()},
        "training_cases": len(combined["train"]),
        "validation_cases": len(combined["validation"]),
        "replay": {
            "train": "120 original training cases",
            "validation": "40 original validation cases",
        },
        "wordings": {split: list(wordings) for split, wordings in WORDINGS.items()},
        "provenance": provenance,
        "rules": [
            "Reserve test invoices FIRST, then validation, then training; seed-0 shuffle.",
            "Exclude every product observed in the earlier 100-invoice UCI experiment.",
            "Fresh invoice rows, product descriptions and question wording families "
            "are split-disjoint.",
            "No fresh request or numeric reference call overlaps the 745 observed prior cases.",
            "Training/validation get complete, missing-price and missing-quantity invoice triples.",
            "Test gets 100 complete cases and 50 of each missing-information type, "
            "paired by invoice.",
            "Each missing-information test group includes both null and omitted fields.",
            "Missing fields are withheld for every item; no default price or quantity is assumed.",
            "Replay only original train/validation data in their original splits; "
            "never prior tests.",
        ],
        "limitations": [
            "Real transaction values with authored questions, not genuine customer conversations.",
            "Shared JSON/prose/table formats and task semantics despite distinct "
            "question wordings.",
            "Observed original validation replay is selection data, not independent evidence.",
            "Small filtered invoices, unknown pretraining contamination and customer dependence.",
            "Larger training data changes optimizer-step budget; "
            "not a data-only causal comparison.",
        ],
    }
    with (output / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
        stream.write("\n")
