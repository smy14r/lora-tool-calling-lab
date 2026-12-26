import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from reliable_tool_calling_lora.cli import main
from reliable_tool_calling_lora.evaluation import evaluate_case, load_cases
from reliable_tool_calling_lora.holdout import audit_holdout, build_holdout, write_holdout
from reliable_tool_calling_lora.pilot import audit_splits, build_pilot, verify_pilot, write_pilot


def test_pilot_has_balanced_examples_and_family_disjoint_splits():
    splits = build_pilot()
    assert {name: len(cases) for name, cases in splits.items()} == {
        "train": 120,
        "validation": 40,
        "test": 40,
        "held_out": 12,
    }
    families = {name: {case.family_id for case in cases} for name, cases in splits.items()}
    for left in families:
        for right in families:
            if left != right:
                assert families[left].isdisjoint(families[right])
    for name in ("train", "validation", "test"):
        cases = splits[name]
        expected_per_label = len(cases) // 5
        for label in ("convert_length", "add_days", "calculate_total", "filter_catalog", None):
            assert sum(case.reference_call["name"] == label for case in cases) == expected_per_label
        assert all("lookup_record" not in case.available_tools for case in cases)
    assert all(case.reference_call["name"] == "lookup_record" for case in splits["held_out"])


def test_independent_references_execute_and_include_boundaries():
    splits = build_pilot()
    for cases in splits.values():
        for case in cases:
            record = evaluate_case(case, json.dumps(case.reference_call))
            field = (
                "no_call_correct" if case.reference_call["name"] is None else "execution_success"
            )
            assert record[field] is True, case.id
    dates = splits["train"]
    assert any(
        case.expected_result == {"date": "2024-02-29"}
        for case in dates
        if case.reference_call["name"] == "add_days"
    )
    assert any(case.expected_result == {"total": 1.0} for case in dates)
    assert any(case.expected_result == {"items": []} for case in dates)


def test_numeric_ranges_overlap_instead_of_being_separated_by_split():
    splits = build_pilot()
    for name in ("train", "validation", "test"):
        values = [
            case.reference_call["arguments"]["value"]
            for case in splits[name]
            if case.reference_call["name"] == "convert_length"
        ]
        assert min(values) < 100
        assert max(values) > 400


@pytest.mark.parametrize("violation", ["family", "request", "call", "held_out", "reference"])
def test_audit_rejects_leakage_and_invalid_references(violation):
    splits = build_pilot()
    train = splits["train"][0]
    test = splits["test"][0]
    if violation == "family":
        splits["test"][0] = replace(test, family_id=train.family_id)
    elif violation == "request":
        splits["test"][0] = replace(test, request="  " + train.request.upper() + "  ")
    elif violation == "call":
        splits["test"][0] = replace(
            test, reference_call=train.reference_call, expected_result=train.expected_result
        )
    elif violation == "held_out":
        splits["train"][0] = replace(
            train, available_tools=(*train.available_tools, "lookup_record")
        )
    else:
        splits["train"][0] = replace(train, expected_result={"value": -1, "unit": "m"})
    with pytest.raises(ValueError):
        audit_splits(splits)


def test_generation_and_manifest_are_reproducible_and_evaluator_compatible(tmp_path, capsys):
    first, second = tmp_path / "first", tmp_path / "second"
    assert main(["prepare-pilot", "--output", str(first)]) == 0
    write_pilot(second)
    for path in first.iterdir():
        assert path.read_bytes() == (second / path.name).read_bytes()
    assert main(["verify-pilot", "--data", str(first)]) == 0
    cases = load_cases(first / "train.jsonl")
    assert cases[0].family_id is not None
    assert cases[0].split == "train"
    assert (
        evaluate_case(cases[0], json.dumps(cases[0].reference_call))["family_id"]
        == cases[0].family_id
    )
    assert "212" in capsys.readouterr().out
    with pytest.raises(FileExistsError):
        write_pilot(first)


def test_manifest_detects_edits_even_when_reference_remains_valid(tmp_path):
    output = tmp_path / "pilot"
    write_pilot(output)
    path = output / "train.jsonl"
    rows = path.read_text().splitlines()
    row = json.loads(rows[0])
    row["request"] += " Please."
    rows[0] = json.dumps(row)
    path.write_text("\n".join(rows) + "\n")
    with pytest.raises(ValueError, match="manifest"):
        verify_pilot(output)


def test_holdout_references_and_scenario_composition():
    groups = build_holdout()
    for group, cases in groups.items():
        assert len(cases) == 64
        assert len({case.family_id for case in cases}) == 16
        assert set(Counter(case.family_id for case in cases).values()) == {4}
        assert all(case.split == "test" for case in cases)
        assert Counter(case.reference_call["name"] for case in cases) == (
            {
                name: 16
                for name in ("convert_length", "add_days", "calculate_total", "filter_catalog")
            }
            if group in ("paraphrases", "boundaries")
            else {None: 64}
        )
        for case in cases:
            field = "execution_success" if case.reference_call["name"] else "no_call_correct"
            assert evaluate_case(case, json.dumps(case.reference_call))[field] is True
    assert any(case.expected_result == {"total": 13.0} for case in groups["boundaries"])
    assert any(case.expected_result == {"date": "2040-02-29"} for case in groups["boundaries"])


@pytest.mark.parametrize("violation", ["request", "call", "family", "reference"])
def test_holdout_rejects_prior_overlap_and_wrong_references(violation):
    groups = build_holdout()
    prior = build_pilot()["train"][0]
    case = groups["paraphrases"][0]
    if violation == "request":
        case = replace(case, request="  " + prior.request.upper() + "  ")
    elif violation == "call":
        case = replace(
            case, reference_call=prior.reference_call, expected_result=prior.expected_result
        )
    elif violation == "family":
        case = replace(case, family_id=prior.family_id)
    else:
        case = replace(case, expected_result={"value": -1, "unit": "cm"})
    groups["paraphrases"][0] = case
    with pytest.raises(ValueError):
        audit_holdout(groups, [prior])


def test_holdout_cli_is_reproducible_and_does_not_overwrite(tmp_path):
    prior = Path(__file__).resolve().parents[1] / "data"
    first, second = tmp_path / "first", tmp_path / "second"
    command = ["prepare-holdout", "--prior-data", str(prior), "--output", str(first)]
    assert main(command) == 0
    write_holdout(prior, second)
    for path in first.iterdir():
        assert path.read_bytes() == (second / path.name).read_bytes()
    assert sum(len(load_cases(first / f"{group}.jsonl")) for group in build_holdout()) == 256
    marker = (first / "manifest.json").read_bytes()
    assert main(command) == 2
    assert (first / "manifest.json").read_bytes() == marker
