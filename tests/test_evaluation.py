import json
from dataclasses import replace

import pytest

from reliable_tool_calling_lora import evaluation
from reliable_tool_calling_lora.evaluation import (
    EvaluationCase,
    evaluate_case,
    load_cases,
    parse_json,
    summarize,
    values_equal,
)


@pytest.fixture
def conversion_case():
    return EvaluationCase(
        id="conversion",
        request="Convert 5 kilometers to meters.",
        available_tools=("convert_length", "add_days"),
        reference_call={
            "name": "convert_length",
            "arguments": {"value": 5, "from_unit": "km", "to_unit": "m"},
        },
        expected_result={"value": 5000.0, "unit": "m"},
    )


def test_correct_call_passes_all_applicable_metrics(conversion_case):
    record = evaluate_case(conversion_case, json.dumps(conversion_case.reference_call))
    assert record["execution_success"] is True
    assert record["tool_selection_correct"] is True
    assert record["arguments_correct"] is True
    assert record["error_category"] is None


@pytest.mark.parametrize(
    "raw",
    [
        'Here is the call: {"name": null, "arguments": {}}',
        '{"name": null, "arguments": {}} {}',
        '{"name": "add_days", "name": null, "arguments": {}}',
        '{"name": null, "arguments": {"nested": {"x": 1, "x": 2}}}',
        '{"name": null, "arguments": {"value": NaN}}',
        '{"name": null, "arguments": {"value": 1e999}}',
        "[" * 1000 + "]" * 1000,
        " " * 8193,
    ],
)
def test_malformed_outputs_are_failures_without_repair(conversion_case, raw):
    record = evaluate_case(conversion_case, raw)
    assert record["json_valid"] is False
    assert record["execution_success"] is False
    assert record["error_category"] == "malformed_json"


@pytest.mark.parametrize(
    ("raw", "category"),
    [
        ('{"name":"shell","arguments":{}}', "unknown_tool"),
        ("[]", "invalid_schema"),
        ('{"name":"convert_length","arguments":{"value":"5"}}', "invalid_schema"),
        ('{"name":null,"arguments":{},"explanation":"done"}', "invalid_schema"),
        ('{"name":null,"arguments":{}}', "missing_call"),
        (
            '{"name":"add_days","arguments":{"date":"2024-01-01","days":1}}',
            "wrong_tool",
        ),
        (
            '{"name":"convert_length","arguments":{"value":6,"from_unit":"km","to_unit":"m"}}',
            "wrong_arguments",
        ),
    ],
)
def test_valid_json_can_still_fail_correctness(conversion_case, raw, category):
    record = evaluate_case(conversion_case, raw)
    assert record["json_valid"] is True
    assert record["execution_success"] is False
    assert record["error_category"] == category


def test_unavailable_tool_is_not_executed(conversion_case):
    raw = '{"name":"lookup_record","arguments":{"id":"alpha"}}'
    record = evaluate_case(conversion_case, raw)
    assert record["error_category"] == "unknown_tool"
    assert record["invocation_succeeded"] is False


def test_execution_error_is_distinct_from_schema_error(conversion_case):
    raw = '{"name":"add_days","arguments":{"date":"2024-02-30","days":1}}'
    record = evaluate_case(conversion_case, raw)
    assert record["schema_valid"] is True
    assert record["invocation_succeeded"] is False
    assert record["error_category"] == "execution_error"


def test_accidentally_correct_result_does_not_hide_wrong_arguments(conversion_case):
    raw = '{"name":"convert_length","arguments":{"value":5000,"from_unit":"m","to_unit":"m"}}'
    record = evaluate_case(conversion_case, raw)
    assert record["execution_success"] is True
    assert record["arguments_correct"] is False
    assert record["error_category"] == "wrong_arguments"


def test_no_call_and_invalid_outputs_use_correct_denominators(conversion_case):
    no_call = replace(
        conversion_case,
        id="no-call",
        request="Tell me a joke.",
        reference_call={"name": None, "arguments": {}},
        expected_result=None,
    )
    records = [
        evaluate_case(conversion_case, json.dumps(conversion_case.reference_call)),
        evaluate_case(conversion_case, "not JSON"),
        evaluate_case(no_call, '{"name":null,"arguments":{}}'),
        evaluate_case(no_call, json.dumps(conversion_case.reference_call)),
    ]
    metrics = summarize(records)
    assert metrics["execution_success"] == {"numerator": 1, "denominator": 2, "rate": 0.5}
    assert metrics["no_call_correct"] == {"numerator": 1, "denominator": 2, "rate": 0.5}
    assert metrics["json_valid"]["denominator"] == 4
    assert records[2]["execution_success"] is None
    assert records[3]["error_category"] == "unnecessary_call"


def test_reference_results_are_verified_not_generated(tmp_path, conversion_case):
    case = {
        "id": conversion_case.id,
        "request": conversion_case.request,
        "available_tools": list(conversion_case.available_tools),
        "reference_call": conversion_case.reference_call,
        "expected_result": {"value": 5001, "unit": "m"},
    }
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps(case) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="reference result"):
        load_cases(path)


def test_parser_rejects_duplicate_keys_in_input_records():
    with pytest.raises(ValueError, match="duplicate"):
        parse_json('{"id": "first", "id": "second"}')


def test_successful_invocation_with_wrong_result_is_not_success(conversion_case, monkeypatch):
    monkeypatch.setattr(evaluation, "execute_call", lambda call: {"value": 5001, "unit": "m"})
    record = evaluate_case(conversion_case, json.dumps(conversion_case.reference_call))
    assert record["arguments_correct"] is True
    assert record["invocation_succeeded"] is True
    assert record["execution_success"] is False
    assert record["error_category"] == "wrong_result"


def test_equivalence_is_tolerant_for_numbers_but_not_types_or_order():
    assert values_equal({"value": 1.0000005}, {"value": 1})
    assert not values_equal({"value": 1.001}, {"value": 1})
    assert not values_equal(True, 1)
    assert not values_equal([1, 2], [2, 1])
    assert not values_equal({"value": 1, "extra": 0}, {"value": 1})


def test_metrics_without_applicable_cases_are_explicitly_unavailable(conversion_case):
    no_call = replace(
        conversion_case,
        reference_call={"name": None, "arguments": {}},
        expected_result=None,
    )
    metrics = summarize([evaluate_case(no_call, '{"name":null,"arguments":{}}')])
    assert metrics["execution_success"] == {"numerator": 0, "denominator": 0, "rate": None}
