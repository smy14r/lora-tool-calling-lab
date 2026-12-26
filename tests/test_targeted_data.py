import json

import pytest

from reliable_tool_calling_lora.evaluation import evaluate_case
from reliable_tool_calling_lora.real_data import RetailLine
from reliable_tool_calling_lora.targeted_data import (
    TARGET_GROUPS,
    WORDINGS,
    partition_targeted,
    targeted_case,
)


def invoices():
    return [
        [RetailLine(index + 2, f"PRODUCT-{index}", index + 1, index + 0.37)] for index in range(20)
    ]


@pytest.mark.parametrize("index", range(6))
def test_complete_and_missing_cases_cover_all_formats_without_invented_values(index):
    lines = [RetailLine(2, "FIRST", 2, 1.25), RetailLine(3, "SECOND", 3, 4.75)]
    complete = targeted_case(lines, "train", index, "complete_totals")
    assert complete.expected_result == {"total": 16.75}
    assert evaluate_case(complete, json.dumps(complete.reference_call))["execution_success"]
    for group in TARGET_GROUPS[1:]:
        missing = targeted_case(lines, "train", index, group)
        assert missing.family_id == complete.family_id
        assert missing.reference_call == {"name": None, "arguments": {}}
        assert missing.expected_result is None
        assert evaluate_case(missing, json.dumps(missing.reference_call))["no_call_correct"]
        if group == "missing_prices":
            assert "1.25" not in missing.request and "4.75" not in missing.request
        if index % 3 == 0:
            display = json.loads(missing.request.split("Purchase entries: ", 1)[1])
            field = "unit_price" if group == "missing_prices" else "quantity"
            assert all(item.get(field) is None for item in display)


def test_partition_is_reproducible_disjoint_and_excludes_prior_products_and_calls():
    source = invoices()
    prior = [targeted_case(source[0], "test", 0, "complete_totals")]
    counts = {"test": 4, "validation": 2, "train": 2}
    first = partition_targeted(source, prior, {"product-1"}, counts=counts)
    assert first == partition_targeted(source, prior, {"product-1"}, counts=counts)
    splits, provenance = first
    assert {split: len(cases) for split, cases in splits.items()} == {
        "test": 8,
        "validation": 6,
        "train": 6,
    }
    row_sets = {
        split: {
            row
            for entry in provenance
            if entry["split"] == split
            for row in entry["source_xlsx_rows"]
        }
        for split in splits
    }
    assert all(2 not in rows and 3 not in rows for rows in row_sets.values())
    assert row_sets["train"].isdisjoint(row_sets["validation"] | row_sets["test"])
    assert row_sets["validation"].isdisjoint(row_sets["test"])
    for left in WORDINGS:
        for right in WORDINGS:
            if left != right:
                assert set(WORDINGS[left]).isdisjoint(WORDINGS[right])
    assert sum(case.id.endswith("-missing_prices") for case in splits["test"]) == 2
    assert sum(case.id.endswith("-missing_quantities") for case in splits["test"]) == 2
    for group in TARGET_GROUPS[1:]:
        assert {
            entry["missing_representation"]
            for entry in provenance
            if entry["split"] == "test" and group in entry["groups"]
        } == {"null", "omitted"}


def test_products_cannot_cross_partitions_even_when_invoice_rows_differ():
    source = [
        [RetailLine(index + 2, "ONLY-PRODUCT", index + 1, index + 0.37)] for index in range(20)
    ]
    with pytest.raises(ValueError, match="validation"):
        partition_targeted(source, [], set(), counts={"test": 2, "validation": 1, "train": 1})


def test_insufficient_fresh_invoices_and_invalid_groups_fail_explicitly():
    with pytest.raises(ValueError, match="need 100"):
        partition_targeted(invoices(), [], set())
    with pytest.raises(ValueError, match="even"):
        partition_targeted(invoices(), [], set(), counts={"test": 3, "validation": 1, "train": 1})
    with pytest.raises(ValueError, match="unknown"):
        targeted_case(invoices()[0], "test", 0, "unsupported")
