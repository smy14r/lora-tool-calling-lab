from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Sequence
from decimal import ROUND_HALF_EVEN, Decimal
from pathlib import Path

from .evaluation import EvaluationCase, case_to_record, load_cases, values_equal
from .holdout import GROUPS
from .tools import (
    JsonObject,
    JsonValue,
    execute_call,
    require_number,
    require_object,
    require_string,
)

SOURCE_REVISION = "e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac"
SOURCE_SHA256 = "e9b5d671812b5ca2fbd7b625a37d5c99a19576c37252cdc806defe256aea6dad"
SOURCE_URL = (
    "https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2/resolve/"
    f"{SOURCE_REVISION}/glaive-function-calling-v2.json"
)
AVAILABLE_TOOLS = ("convert_length", "add_days", "calculate_total", "filter_catalog")
_CALL = re.compile(
    r'<functioncall>\s*\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"arguments"\s*:\s*'
    r"'(.*?)'\s*\}\s*<\|endoftext\|>",
    re.DOTALL,
)
_CANDIDATES = {"convert_units", "convert_length", "calculate_total", "calculate_total_cost"}


def build_external(
    rows: Sequence[JsonObject], prior: Sequence[EvaluationCase]
) -> tuple[list[EvaluationCase], JsonObject]:
    counts: Counter[str] = Counter()
    cases: list[EvaluationCase] = []
    provenance: list[JsonValue] = []
    requests = {" ".join(case.request.lower().split()) for case in prior}
    calls = [case.reference_call for case in prior if case.reference_call["name"] is not None]
    for index, row in enumerate(rows):
        system = require_string(row["system"])
        chat = require_string(row["chat"])
        for turn, block in enumerate(re.split(r"(?m)^USER:\s*", chat)[1:]):
            matches = _CALL.findall(block)
            if len(matches) != 1 or matches[0][0] not in _CANDIDATES:
                continue
            counts["candidate_turns"] += 1
            name, raw_arguments = matches[0]
            if name.startswith("convert"):
                counts["conversion_contract_not_admitted"] += 1
                continue
            arguments: JsonValue = json.loads(raw_arguments)
            if not isinstance(arguments, dict):
                counts["non_item_total_contract"] += 1
                continue
            args = arguments
            if set(args) != {"items"} or not isinstance(args["items"], list):
                counts["non_item_total_contract"] += 1
                continue
            request = block.split("ASSISTANT:", 1)[0].strip()
            items: list[JsonValue] = []
            total = Decimal("0")
            supported = True
            for item_value in args["items"]:
                item = require_object(item_value)
                if not {"price", "quantity"} <= item.keys() or not item.keys() <= {
                    "price",
                    "quantity",
                    "name",
                    "product_name",
                }:
                    supported = False
                    break
                price = require_number(item["price"])
                quantity = require_number(item["quantity"])
                if not quantity.is_integer():
                    supported = False
                    break
                for value in (price, quantity):
                    if (
                        re.search(rf"(?<![\d.]){re.escape(format(value, 'g'))}(?![\d.])", request)
                        is None
                    ):
                        supported = False
                items.append({"unit_price": item["price"], "quantity": item["quantity"]})
                total += Decimal(str(item["price"])) * Decimal(str(item["quantity"]))
            if not supported or "total" not in request.lower():
                counts["not_self_contained"] += 1
                continue
            if not re.search(rf'"name"\s*:\s*"{re.escape(name)}"', system):
                raise ValueError(f"source row {index}: called function absent from schema")
            response_parts = block.split("FUNCTION RESPONSE:", 1)
            if len(response_parts) != 2:
                raise ValueError(f"source row {index}: missing original execution response")
            response_value: JsonValue = json.JSONDecoder().raw_decode(response_parts[1].lstrip())[0]
            response = require_object(response_value)
            original = response.get("total_cost")
            expected: JsonObject = {
                "total": float(total.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN))
            }
            if not values_equal(original, expected["total"]):
                counts["inconsistent_source_oracle"] += 1
                continue
            call: JsonObject = {"name": "calculate_total", "arguments": {"items": items}}
            if not values_equal(execute_call(call), expected):
                raise ValueError(f"source row {index}: independent reference/executor mismatch")
            normalized = " ".join(request.lower().split())
            if normalized in requests or any(values_equal(call, previous) for previous in calls):
                counts["prior_or_internal_overlap"] += 1
                continue
            case = EvaluationCase(
                f"glaive-{index}-{turn}",
                request,
                AVAILABLE_TOOLS,
                call,
                expected,
                "external-glaive-cart",
                "test",
            )
            cases.append(case)
            requests.add(normalized)
            calls.append(call)
            provenance.append(
                {
                    "case_id": case.id,
                    "source_row_index": index,
                    "source_user_turn": turn,
                    "original_function": name,
                    "original_arguments": args,
                    "original_response": response,
                    "original_system": system,
                }
            )
            counts["accepted"] += 1
    return cases, {
        "source_rows_reviewed": len(rows),
        "candidate_counts": dict(counts),
        "provenance": provenance,
    }


def write_external(source: Path, prior_data: Path, output: Path) -> None:
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    if source_hash != SOURCE_SHA256:
        raise ValueError("external source does not match the reviewed pinned Glaive SHA256")
    raw: JsonValue = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("external source must be a JSON array")
    prior_paths = [
        *(
            prior_data / "pilot" / f"{split}.jsonl"
            for split in ("train", "validation", "test", "held_out")
        ),
        *(
            prior_data / suite / f"{group}.jsonl"
            for suite in ("stress-v1", "holdout-v1")
            for group in GROUPS
        ),
        prior_data / "smoke_cases.jsonl",
    ]
    prior = [case for path in prior_paths for case in load_cases(path)]
    cases, audit = build_external([require_object(row) for row in raw], prior)
    if not cases:
        raise ValueError("no compatible, consistent, non-overlapping external cases")
    output.mkdir(parents=True, exist_ok=False)
    destination = output / "cases.jsonl"
    with destination.open("x", encoding="utf-8") as stream:
        for case in cases:
            stream.write(json.dumps(case_to_record(case), allow_nan=False) + "\n")
    load_cases(destination)
    manifest: JsonObject = {
        "status": "verified",
        "source_url": SOURCE_URL,
        "source_revision": SOURCE_REVISION,
        "source_sha256": source_hash,
        "license": "Apache-2.0",
        "license_metadata_url": (
            "https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2/raw/"
            f"{SOURCE_REVISION}/README.md"
        ),
        "cases_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "prior_cases_reviewed": len(prior),
        "prior_data_sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in prior_paths
        },
        "audit": audit,
        "adaptations": [
            "User request retained verbatim apart from surrounding whitespace.",
            "Original item-total function renamed calculate_total; price renamed unit_price.",
            "Item names removed; original availability replaced by four frozen tools.",
            "Independent decimal total checked against original response and local executor.",
        ],
        "limitations": [
            "Compatibility-selected external synthetic requests, not native BFCL results.",
            "Only item totals admitted; source conversions were outside the reviewed metric scope.",
            "A tiny single-family check cannot complete adequate independent validation.",
            "Template lineage, base-model contamination, and population independence unknown.",
        ],
    }
    with (output / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
        stream.write("\n")
