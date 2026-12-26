import json
from collections import Counter

import pytest

from reliable_tool_calling_lora.balanced_data import WORDINGS, paired_guard, partition_balanced
from reliable_tool_calling_lora.evaluation import evaluate_case
from reliable_tool_calling_lora.real_data import RetailLine
from reliable_tool_calling_lora.targeted_data import WORDINGS as OLD_WORDINGS
from reliable_tool_calling_lora.targeted_data import targeted_case


def source():
    return [
        [RetailLine(index + 2, f"PRODUCT-{index}", index + 1, index + 0.37)] for index in range(40)
    ]


def test_balancing_keeps_complete_cases_and_both_missing_forms_without_duplicate_requests():
    counts = {"test": 8, "validation": 2, "train": 8}
    splits, provenance = partition_balanced(source(), [], set(), counts=counts)
    assert {name: len(cases) for name, cases in splits.items()} == {
        "test": 16,
        "validation": 6,
        "train": 16,
    }
    assert Counter(case.id.rsplit("-", 1)[1] for case in splits["train"]) == {
        "complete_totals": 8,
        "missing_prices": 4,
        "missing_quantities": 4,
    }
    assert len({case.request for cases in splits.values() for case in cases}) == 38
    for split in ("train", "test"):
        for group in ("missing_prices", "missing_quantities"):
            forms = Counter(
                entry["missing_representation"]
                for entry in provenance
                if entry["split"] == split and group in entry["groups"]
            )
            assert forms == {"null": 2, "omitted": 2}
    for cases in splits.values():
        for case in cases:
            field = "execution_success" if case.reference_call["name"] else "no_call_correct"
            assert evaluate_case(case, json.dumps(case.reference_call))[field]
            assert case.request.split("\n", 1)[0] in WORDINGS[case.split]


def test_reproducible_selection_excludes_observed_products_calls_and_cross_split_rows():
    invoices = source()
    prior = [targeted_case(invoices[0], "test", 0, "complete_totals")]
    args = (invoices, prior, {"product-1"})
    counts = {"test": 8, "validation": 2, "train": 8}
    first = partition_balanced(*args, counts=counts)
    assert first == partition_balanced(*args, counts=counts)
    _, provenance = first
    rows = {
        split: {
            row
            for entry in provenance
            if entry["split"] == split
            for row in entry["source_xlsx_rows"]
        }
        for split in counts
    }
    assert all(not ({2, 3} & values) for values in rows.values())
    assert rows["train"].isdisjoint(rows["test"] | rows["validation"])
    assert rows["test"].isdisjoint(rows["validation"])
    assert set(WORDINGS["train"]).isdisjoint(set(WORDINGS["test"]) | set(WORDINGS["validation"]))
    assert set(WORDINGS["test"]).isdisjoint(WORDINGS["validation"])
    assert set(sum(WORDINGS.values(), ())).isdisjoint(sum(OLD_WORDINGS.values(), ()))


def test_invalid_balance_and_insufficient_source_fail_explicitly():
    with pytest.raises(ValueError, match="divisible"):
        partition_balanced(source(), [], set(), counts={"test": 8, "validation": 2, "train": 7})
    with pytest.raises(ValueError, match="need 100"):
        partition_balanced(source(), [], set())


@pytest.mark.parametrize("regression", (None, "complete_totals", "replay"))
def test_guard_rejects_complete_and_replay_regressions(regression):
    def metrics(numerator, denominator):
        return {"numerator": numerator, "denominator": denominator, "rate": numerator / denominator}

    old = {
        "complete_totals": {"execution_success": metrics(19, 20)},
        "missing_prices": {"no_call_correct": metrics(0, 20)},
        "missing_quantities": {"no_call_correct": metrics(0, 20)},
        "replay": {"execution_success": metrics(32, 32), "no_call_correct": metrics(8, 8)},
    }
    new = {
        "complete_totals": {"execution_success": metrics(19, 20)},
        "missing_prices": {"no_call_correct": metrics(12, 20)},
        "missing_quantities": {"no_call_correct": metrics(12, 20)},
        "replay": {"execution_success": metrics(32, 32), "no_call_correct": metrics(8, 8)},
    }
    if regression == "complete_totals":
        new[regression]["execution_success"] = metrics(18, 20)
    elif regression == "replay":
        new[regression]["no_call_correct"] = metrics(7, 8)
    assert paired_guard(old, new)["passed"] is (regression is None)
    new["missing_prices"]["no_call_correct"] = metrics(0, 20)
    assert paired_guard(old, new)["passed"] is False
    new["missing_prices"]["no_call_correct"] = metrics(1, 10)
    with pytest.raises(ValueError, match="matched"):
        paired_guard(old, new)
