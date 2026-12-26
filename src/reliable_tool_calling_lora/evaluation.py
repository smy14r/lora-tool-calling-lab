from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn, TypedDict

from jsonschema import Draft202012Validator, ValidationError

from .tools import (
    TOOL_REGISTRY,
    InvalidCall,
    JsonObject,
    JsonValue,
    execute_call,
    object_schema,
    require_object,
    require_string,
    tool_definitions,
    validate_call,
)

MAX_OUTPUT_CHARS = 8192
MAX_JSON_CHARS = 16384
ABSOLUTE_TOLERANCE = 1e-6
RELATIVE_TOLERANCE = 1e-9


def _finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("non-finite JSON number")
    return value


def _reject_constant(token: str) -> NoReturn:
    raise ValueError(f"non-standard JSON constant: {token}")


def _unique_object(pairs: list[tuple[str, JsonValue]]) -> JsonObject:
    result: JsonObject = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _check_depth(value: JsonValue, depth: int = 0) -> None:
    if depth > 32:
        raise ValueError("JSON nesting exceeds 32 levels")
    if isinstance(value, dict):
        for item in value.values():
            _check_depth(item, depth + 1)
    elif isinstance(value, list):
        for item in value:
            _check_depth(item, depth + 1)


def parse_json(raw: str) -> JsonValue:
    if len(raw) > MAX_JSON_CHARS:
        raise ValueError(f"JSON record exceeds {MAX_JSON_CHARS} characters")
    try:
        value: JsonValue = json.loads(
            raw,
            object_pairs_hook=_unique_object,
            parse_float=_finite_float,
            parse_constant=_reject_constant,
        )
    except RecursionError as error:
        raise ValueError("JSON nesting exceeds supported limits") from error
    _check_depth(value)
    return value


def values_equal(actual: JsonValue, expected: JsonValue) -> bool:
    if isinstance(actual, bool) or isinstance(expected, bool):
        return type(actual) is type(expected) and actual == expected
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return math.isclose(
            actual, expected, rel_tol=RELATIVE_TOLERANCE, abs_tol=ABSOLUTE_TOLERANCE
        )
    if isinstance(actual, dict) and isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            values_equal(actual[key], expected[key]) for key in actual
        )
    if isinstance(actual, list) and isinstance(expected, list):
        return len(actual) == len(expected) and all(
            values_equal(left, right) for left, right in zip(actual, expected, strict=True)
        )
    return type(actual) is type(expected) and actual == expected


@dataclass(frozen=True)
class EvaluationCase:
    id: str
    request: str
    available_tools: tuple[str, ...]
    reference_call: JsonObject
    expected_result: JsonValue
    family_id: str | None = None
    split: str | None = None


def case_to_record(case: EvaluationCase) -> JsonObject:
    record: JsonObject = {
        "id": case.id,
        "request": case.request,
        "available_tools": list(case.available_tools),
        "reference_call": case.reference_call,
        "expected_result": case.expected_result,
    }
    if case.family_id is not None:
        record["family_id"] = case.family_id
    if case.split is not None:
        record["split"] = case.split
    return record


_CASE_SCHEMA = object_schema(
    {
        "id": {"type": "string", "minLength": 1, "maxLength": 64},
        "request": {"type": "string", "minLength": 1, "maxLength": 2000},
        "available_tools": {
            "type": "array",
            "items": {"type": "string", "enum": list(TOOL_REGISTRY)},
            "minItems": 1,
            "maxItems": 5,
            "uniqueItems": True,
        },
        "reference_call": {"type": "object"},
        "expected_result": {},
        "family_id": {"type": "string", "minLength": 1, "maxLength": 64},
        "split": {"type": "string", "enum": ["train", "validation", "test", "held_out"]},
    },
    ("id", "request", "available_tools", "reference_call", "expected_result"),
)


def read_jsonl(path: Path) -> list[JsonObject]:
    rows: list[JsonObject] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, raw in enumerate(stream, 1):
            if not raw.strip():
                continue
            try:
                rows.append(require_object(parse_json(raw)))
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
    if not rows:
        raise ValueError(f"{path}: no JSONL records")
    return rows


_PREDICTION_SCHEMA = object_schema(
    {
        "id": {"type": "string", "minLength": 1, "maxLength": 64},
        "raw_output": {"type": "string"},
    },
    ("id", "raw_output"),
)


def load_predictions(path: Path, cases: Sequence[EvaluationCase]) -> dict[str, str]:
    predictions: dict[str, str] = {}
    for row in read_jsonl(path):
        try:
            Draft202012Validator(_PREDICTION_SCHEMA).validate(row)
        except ValidationError as error:
            raise ValueError(f"invalid prediction: {error.message}") from error
        identifier = require_string(row["id"])
        if identifier in predictions:
            raise ValueError(f"duplicate prediction id: {identifier}")
        predictions[identifier] = require_string(row["raw_output"])
    expected = {case.id for case in cases}
    missing = expected - predictions.keys()
    unknown = predictions.keys() - expected
    if missing or unknown:
        raise ValueError(
            f"prediction ids mismatch: missing={sorted(missing)}, unknown={sorted(unknown)}"
        )
    return predictions


def load_cases(path: Path) -> list[EvaluationCase]:
    cases: list[EvaluationCase] = []
    seen: set[str] = set()
    for data in read_jsonl(path):
        try:
            Draft202012Validator(_CASE_SCHEMA).validate(data)
        except ValidationError as error:
            raise ValueError(f"invalid case: {error.message}") from error
        identifier = require_string(data["id"])
        if identifier in seen:
            raise ValueError(f"duplicate case id: {identifier}")
        seen.add(identifier)
        names = data["available_tools"]
        if not isinstance(names, list):
            raise ValueError("available_tools must be a list")
        available_tools = tuple(require_string(name) for name in names)
        reference = validate_call(data["reference_call"], available_tools)
        expected = data["expected_result"]
        if reference["name"] is None:
            if expected is not None:
                raise ValueError(f"{identifier}: no-call reference result must be null")
        else:
            try:
                actual = execute_call(reference)
            except (ValueError, OverflowError) as error:
                raise ValueError(f"{identifier}: reference execution failed: {error}") from error
            if not values_equal(actual, expected):
                raise ValueError(f"{identifier}: reference result does not match tool execution")
        cases.append(
            EvaluationCase(
                id=identifier,
                request=require_string(data["request"]),
                available_tools=available_tools,
                reference_call=reference,
                expected_result=expected,
                family_id=(require_string(data["family_id"]) if "family_id" in data else None),
                split=require_string(data["split"]) if "split" in data else None,
            )
        )
    return cases


def evaluate_case(case: EvaluationCase, raw_output: str) -> JsonObject:
    reference = validate_call(case.reference_call, case.available_tools)
    requires_tool = reference["name"] is not None
    record: JsonObject = {
        "id": case.id,
        "request": case.request,
        "tool_definitions": [item for item in tool_definitions(case.available_tools)],
        "reference_call": reference,
        "expected_result": case.expected_result,
        "raw_output": raw_output,
        "parsed_call": None,
        "requires_tool": requires_tool,
        "json_valid": False,
        "schema_valid": False,
        "tool_selection_correct": False,
        "arguments_correct": False,
        "invocation_succeeded": False,
        "execution_success": False if requires_tool else None,
        "no_call_correct": None if requires_tool else False,
        "result": None,
        "error_category": None,
        "error_message": None,
    }
    if case.family_id is not None:
        record["family_id"] = case.family_id
    if case.split is not None:
        record["split"] = case.split
    try:
        if len(raw_output) > MAX_OUTPUT_CHARS:
            raise ValueError(f"output exceeds {MAX_OUTPUT_CHARS} characters")
        parsed = parse_json(raw_output)
    except ValueError as error:
        record.update(error_category="malformed_json", error_message=str(error))
        return record
    record["json_valid"] = True
    record["parsed_call"] = parsed
    try:
        call = validate_call(parsed, case.available_tools)
    except InvalidCall as error:
        record.update(error_category=error.category, error_message=str(error))
        return record
    record["schema_valid"] = True
    selection_correct = call["name"] == reference["name"]
    arguments_correct = selection_correct and values_equal(
        call["arguments"], reference["arguments"]
    )
    record["tool_selection_correct"] = selection_correct
    record["arguments_correct"] = arguments_correct
    if call["name"] is None:
        if requires_tool:
            record.update(error_category="missing_call", error_message="a tool call was required")
        else:
            record["no_call_correct"] = True
        return record
    try:
        result = execute_call(call)
    except (ValueError, OverflowError) as error:
        record.update(error_category="execution_error", error_message=str(error))
        return record
    record["invocation_succeeded"] = True
    record["result"] = result
    if requires_tool:
        record["execution_success"] = values_equal(result, case.expected_result)
    if not requires_tool:
        record.update(error_category="unnecessary_call", error_message="no tool call was expected")
    elif not selection_correct:
        record.update(error_category="wrong_tool", error_message="tool does not match reference")
    elif not arguments_correct:
        record.update(
            error_category="wrong_arguments", error_message="arguments differ from reference"
        )
    elif record["execution_success"] is not True:
        record.update(error_category="wrong_result", error_message="result differs from expected")
    return record


class Metric(TypedDict):
    numerator: int
    denominator: int
    rate: float | None


def summarize(records: Sequence[JsonObject]) -> dict[str, Metric]:
    if not records:
        raise ValueError("cannot summarize an empty evaluation")
    metrics: dict[str, Metric] = {}
    for field in (
        "json_valid",
        "schema_valid",
        "tool_selection_correct",
        "arguments_correct",
        "invocation_succeeded",
        "execution_success",
        "no_call_correct",
    ):
        applicable = [
            record
            for record in records
            if (
                field not in ("invocation_succeeded", "execution_success")
                or record["requires_tool"]
            )
            and (field != "no_call_correct" or not record["requires_tool"])
        ]
        numerator = sum(record[field] is True for record in applicable)
        denominator = len(applicable)
        metrics[field] = {
            "numerator": numerator,
            "denominator": denominator,
            "rate": numerator / denominator if denominator else None,
        }
    return metrics
