from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from openpyxl import load_workbook

from .evaluation import EvaluationCase, case_to_record, load_cases, values_equal
from .external import AVAILABLE_TOOLS
from .holdout import GROUPS
from .tools import JsonObject, JsonValue

SOURCE_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
SOURCE_DOI = "https://doi.org/10.24432/C5BW33"
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
RETAIL_GROUPS = ("complete_totals", "missing_prices")
HEADERS = (
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
)
TEMPLATES = (
    "What is the total cost in GBP for this purchase?",
    "Please work out the full purchase total in pounds.",
    "How much do these purchase lines cost altogether in GBP?",
    "Calculate the total amount in GBP for the listed purchase.",
)


@dataclass(frozen=True)
class RetailLine:
    row: int
    description: str
    quantity: int
    unit_price: float


def read_invoices(source: Path) -> tuple[list[list[RetailLine]], Counter[str]]:
    workbook = load_workbook(source, read_only=True, data_only=True)
    counts: Counter[str] = Counter()
    invoices: dict[str, list[RetailLine]] = {}
    invalid: set[str] = set()
    try:
        if len(workbook.worksheets) != 1:
            raise ValueError("UCI source must contain exactly one worksheet")
        rows = workbook.worksheets[0].iter_rows(values_only=True)
        if tuple(next(rows)) != HEADERS:
            raise ValueError("UCI worksheet columns do not match the documented source")
        for row_number, row in enumerate(rows, 2):
            counts["source_rows_reviewed"] += 1
            invoice_value, _, description, quantity, _, price, _, _ = row
            if isinstance(invoice_value, bool) or not isinstance(invoice_value, (str, int)):
                counts["rows_invalid_invoice_id"] += 1
                continue
            invoice = str(invoice_value).strip()
            if invoice.lower().startswith("c"):
                counts["rows_cancelled"] += 1
                continue
            if len(invoice) != 6 or not invoice.isdigit():
                counts["rows_invalid_invoice_id"] += 1
                continue
            lines = invoices.setdefault(invoice, [])
            if (
                isinstance(quantity, bool)
                or not isinstance(quantity, (int, float))
                or not math.isfinite(quantity)
                or not float(quantity).is_integer()
                or not 1 <= quantity <= 10000
                or isinstance(price, bool)
                or not isinstance(price, (int, float))
                or not math.isfinite(price)
                or not 0 < price <= 10000
                or not isinstance(description, str)
                or not description.strip()
            ):
                invalid.add(invoice)
                counts["rows_invalid_purchase_values"] += 1
                continue
            lines.append(RetailLine(row_number, description.strip(), int(quantity), float(price)))
    finally:
        workbook.close()
    counts["purchase_invoices_seen"] = len(invoices)
    counts["invoices_with_invalid_lines"] = len(invalid)
    eligible: list[list[RetailLine]] = []
    for invoice, lines in sorted(invoices.items()):
        if invoice in invalid:
            continue
        if not 1 <= len(lines) <= 5:
            counts["invoices_outside_one_to_five_lines"] += 1
            continue
        eligible.append(lines)
    counts["eligible_invoices_before_overlap_checks"] = len(eligible)
    return eligible, counts


def invoice_cases(lines: Sequence[RetailLine], index: int) -> tuple[EvaluationCase, EvaluationCase]:
    family = f"uci-invoice-{index:03d}"
    items: list[JsonValue] = [
        {"unit_price": line.unit_price, "quantity": line.quantity} for line in lines
    ]
    display: list[JsonObject] = [
        {"product": line.description, "quantity": line.quantity, "unit_price": line.unit_price}
        for line in lines
    ]
    # Fraction arithmetic checks the executor's Decimal-based, half-even cents independently.
    total = sum((Fraction(str(line.unit_price)) * line.quantity for line in lines), Fraction(0))
    complete = EvaluationCase(
        f"{family}-complete",
        TEMPLATES[index % len(TEMPLATES)] + "\nPurchase lines: " + json.dumps(display),
        AVAILABLE_TOOLS,
        {"name": "calculate_total", "arguments": {"items": items}},
        {"total": float(Fraction(round(total * 100), 100))},
        family,
        "test",
    )
    without_prices: list[JsonValue] = [
        {"product": line.description, "quantity": line.quantity} for line in lines
    ]
    missing = EvaluationCase(
        f"{family}-missing",
        TEMPLATES[index % len(TEMPLATES)]
        + "\nPurchase lines: "
        + json.dumps(without_prices)
        + "\nThe unit prices are not available.",
        AVAILABLE_TOOLS,
        {"name": None, "arguments": {}},
        None,
        family,
        "test",
    )
    return complete, missing


def build_uci(
    source: Path, prior: Sequence[EvaluationCase], *, count: int = 100
) -> tuple[dict[str, list[EvaluationCase]], JsonObject]:
    if count <= 0:
        raise ValueError("invoice count must be positive")
    eligible, counts = read_invoices(source)
    random.Random(0).shuffle(eligible)
    requests = {" ".join(case.request.casefold().split()) for case in prior}
    calls = [case.reference_call for case in prior if case.reference_call["name"] is not None]
    groups: dict[str, list[EvaluationCase]] = {name: [] for name in RETAIL_GROUPS}
    provenance: list[JsonValue] = []
    for lines in eligible:
        complete, missing = invoice_cases(lines, len(provenance))
        pair = (complete, missing)
        normalized = [" ".join(case.request.casefold().split()) for case in pair]
        if any(len(case.request) > 2000 for case in pair):
            counts["selection_rejected_long_request"] += 1
            continue
        if any(request in requests for request in normalized) or any(
            values_equal(complete.reference_call, call) for call in calls
        ):
            counts["selection_rejected_prior_or_internal_overlap"] += 1
            continue
        for name, case in zip(RETAIL_GROUPS, pair, strict=True):
            groups[name].append(case)
        provenance.append(
            {
                "family_id": complete.family_id,
                "source_xlsx_rows": [line.row for line in lines],
                "template_index": len(provenance) % len(TEMPLATES),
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
        requests.update(normalized)
        calls.append(complete.reference_call)
        if len(provenance) == count:
            break
    if len(provenance) != count:
        raise ValueError(f"only {len(provenance)} eligible non-overlapping invoices; need {count}")
    counts["selected_invoices"] = count
    return groups, {"counts": dict(counts), "provenance": provenance}


def write_uci(source: Path, prior_data: Path, output: Path, *, count: int = 100) -> None:
    if output.exists():
        raise FileExistsError(output)
    paths = [
        *(
            prior_data / "pilot" / f"{name}.jsonl"
            for name in ("train", "validation", "test", "held_out")
        ),
        *(
            prior_data / suite / f"{group}.jsonl"
            for suite in ("stress-v1", "holdout-v1")
            for group in GROUPS
        ),
        prior_data / "smoke_cases.jsonl",
        prior_data / "external-glaive-v1" / "selected" / "cases.jsonl",
    ]
    prior = [case for path in paths for case in load_cases(path)]
    groups, audit = build_uci(source, prior, count=count)
    output.mkdir(parents=True)
    hashes: JsonObject = {}
    for group, cases in groups.items():
        path = output / f"{group}.jsonl"
        with path.open("x", encoding="utf-8") as stream:
            for case in cases:
                stream.write(json.dumps(case_to_record(case), allow_nan=False) + "\n")
        load_cases(path)
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest: JsonObject = {
        "status": "verified",
        "source_url": SOURCE_URL,
        "source_doi": SOURCE_DOI,
        "source_xlsx_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "license": "CC-BY-4.0",
        "license_url": LICENSE_URL,
        "selection_seed": 0,
        "cases_sha256": hashes,
        "prior_cases_reviewed": len(prior),
        "prior_data_sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
        },
        "audit": audit,
        "rules": [
            "Whole six-digit non-cancellation invoices; retain all original line multiplicities.",
            "Reject the entire invoice if any purchase line is invalid or missing.",
            "One to five lines, integer quantity 1..10000, finite unit price >0 and <=10000.",
            "Seed-0 shuffle; select 100 invoices without prior/internal request or call overlap.",
            "Keep descriptions, quantities and prices; omit customer IDs, dates and country.",
            "Author four question templates; calculate independent half-even penny totals.",
            "Pair each purchase with a diagnostic request withholding ALL unit prices.",
            "Invoice variants share a family and are evaluation-only; no training split.",
        ],
        "limitations": [
            "Real transaction values, not original customer questions or source tool-call labels.",
            "References are authored arithmetic labels, not retailer-supplied invoice totals.",
            "Missing-price variants are constructed diagnostics, not observed customer requests.",
            "Small filtered invoices test calculate_total only; other tools stay available.",
            "Source contamination, customer dependence and population representativeness unknown.",
            "Once observed, these requests cannot be untouched confirmation for future training.",
        ],
    }
    with (output / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
        stream.write("\n")
