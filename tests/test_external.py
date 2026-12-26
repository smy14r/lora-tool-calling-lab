import hashlib
import json
from pathlib import Path

import pytest

from reliable_tool_calling_lora.external import build_external, write_external
from reliable_tool_calling_lora.holdout import GROUPS
from reliable_tool_calling_lora.tools import JsonObject


def source_row(total: int = 23, request: str | None = None) -> JsonObject:
    return {
        "system": '{"name": "calculate_total_cost", "description": "Total item cost"}',
        "chat": (
            "USER: "
            + (
                request
                or "Calculate the total for 3 apples at $1, 2 milk at $2.5 and 5 bread at $3."
            )
            + "\nASSISTANT: <functioncall> "
            '{"name": "calculate_total_cost", "arguments": \''
            '{"items": [{"name": "apple", "price": 1, "quantity": 3}, '
            '{"name": "milk", "price": 2.5, "quantity": 2}, '
            '{"name": "bread", "price": 3, "quantity": 5}]}'
            "'} <|endoftext|>\nFUNCTION RESPONSE: "
            f'{{"total_cost": {total}}}\nASSISTANT: Done.'
        ),
    }


def test_external_preserves_request_and_maps_consistent_items() -> None:
    cases, audit = build_external([source_row()], [])
    assert len(cases) == 1
    assert cases[0].request.startswith("Calculate the total")
    assert cases[0].expected_result == {"total": 23.0}
    assert cases[0].reference_call == {
        "name": "calculate_total",
        "arguments": {
            "items": [
                {"unit_price": 1, "quantity": 3},
                {"unit_price": 2.5, "quantity": 2},
                {"unit_price": 3, "quantity": 5},
            ]
        },
    }
    assert audit["candidate_counts"] == {"candidate_turns": 1, "accepted": 1}


@pytest.mark.parametrize(
    "row,reason",
    [
        (source_row(total=22), "inconsistent_source_oracle"),
        (source_row(request="Now calculate that total."), "not_self_contained"),
    ],
)
def test_external_excludes_bad_or_context_dependent_oracles(row: JsonObject, reason: str) -> None:
    cases, audit = build_external([row], [])
    assert cases == []
    counts = audit["candidate_counts"]
    assert isinstance(counts, dict) and counts[reason] == 1


def test_external_rejects_prior_and_internal_duplicates() -> None:
    prior, _ = build_external([source_row()], [])
    cases, audit = build_external([source_row(), source_row()], prior)
    assert cases == []
    assert audit["candidate_counts"] == {"candidate_turns": 2, "prior_or_internal_overlap": 2}


def test_external_excludes_array_arguments_for_number_sums() -> None:
    row: JsonObject = {
        "system": '{"name": "calculate_total"}',
        "chat": (
            "USER: Find the total sum of 1 and 2.\n"
            'ASSISTANT: <functioncall> {"name": "calculate_total", '
            "\"arguments\": '[1, 2]'} <|endoftext|>\n"
            'FUNCTION RESPONSE: {"total_cost": 3}'
        ),
    }
    cases, audit = build_external([row], [])
    assert cases == []
    assert audit["candidate_counts"] == {"candidate_turns": 1, "non_item_total_contract": 1}


def test_external_requires_pinned_source_before_creating_output(tmp_path: Path) -> None:
    source = tmp_path / "source.json"
    source.write_text("[]")
    with pytest.raises(ValueError, match="SHA256"):
        write_external(source, tmp_path, tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_external_writer_audits_cases_not_prediction_fixtures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.json"
    source.write_text(json.dumps([source_row()]))
    monkeypatch.setattr(
        "reliable_tool_calling_lora.external.SOURCE_SHA256",
        hashlib.sha256(source.read_bytes()).hexdigest(),
    )
    data = tmp_path / "data"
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
    ]
    record = {
        "id": "prior",
        "request": "Convert 2 m to cm.",
        "available_tools": ["convert_length"],
        "reference_call": {
            "name": "convert_length",
            "arguments": {"value": 2, "from_unit": "m", "to_unit": "cm"},
        },
        "expected_result": {"value": 200, "unit": "cm"},
    }
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record) + "\n")
    (data / "smoke_predictions.jsonl").write_text('{"id": "not-a-case", "output": "bad"}\n')
    output = tmp_path / "selected"
    write_external(source, data, output)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["prior_cases_reviewed"] == 13
    assert len(manifest["prior_data_sha256"]) == 13
    assert manifest["audit"]["candidate_counts"]["accepted"] == 1
