from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import ROUND_HALF_EVEN, Decimal
from typing import TypeAlias

from jsonschema import Draft202012Validator, ValidationError

JsonValue: TypeAlias = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]
JsonObject: TypeAlias = dict[str, JsonValue]


class InvalidCall(ValueError):
    def __init__(self, category: str, message: str) -> None:
        super().__init__(message)
        self.category = category


def require_object(value: JsonValue) -> JsonObject:
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def require_string(value: JsonValue) -> str:
    if not isinstance(value, str):
        raise ValueError("expected a string")
    return value


def require_number(value: JsonValue) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("expected a finite number")
    return float(value)


def object_schema(properties: JsonObject, required: Sequence[str]) -> JsonObject:
    return {
        "type": "object",
        "properties": properties,
        "required": [name for name in required],
        "additionalProperties": False,
    }


def _convert_length(arguments: JsonObject) -> JsonValue:
    factors = {"mm": 0.001, "cm": 0.01, "m": 1.0, "km": 1000.0}
    value = require_number(arguments["value"])
    source = require_string(arguments["from_unit"])
    target = require_string(arguments["to_unit"])
    return {"value": round(value * factors[source] / factors[target], 6), "unit": target}


def _add_days(arguments: JsonObject) -> JsonValue:
    start = date.fromisoformat(require_string(arguments["date"]))
    days = int(require_number(arguments["days"]))
    return {"date": (start + timedelta(days=days)).isoformat()}


def _calculate_total(arguments: JsonObject) -> JsonValue:
    items = arguments["items"]
    if not isinstance(items, list):
        raise ValueError("items must be a list")
    total = Decimal("0")
    for value in items:
        item = require_object(value)
        price = Decimal(str(require_number(item["unit_price"])))
        quantity = int(require_number(item["quantity"]))
        total += price * quantity
    return {"total": float(total.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN))}


_CATALOG: tuple[JsonObject, ...] = (
    {"id": "book-1", "category": "books", "price": 12.5},
    {"id": "book-2", "category": "books", "price": 20.0},
    {"id": "gadget-1", "category": "electronics", "price": 35.0},
    {"id": "gadget-2", "category": "electronics", "price": 35.0},
)
_RECORDS: dict[str, JsonObject] = {
    "alpha": {"id": "alpha", "value": 10},
    "beta": {"id": "beta", "value": 25},
}


def _filter_catalog(arguments: JsonObject) -> JsonValue:
    category = require_string(arguments["category"])
    maximum = require_number(arguments["max_price"])
    sort_by = require_string(arguments.get("sort_by", "price"))
    items = [
        deepcopy(item)
        for item in _CATALOG
        if item["category"] == category and require_number(item["price"]) <= maximum
    ]
    if sort_by == "price":
        items.sort(key=lambda item: (require_number(item["price"]), require_string(item["id"])))
    else:
        items.sort(key=lambda item: require_string(item["id"]))
    return {"items": [item for item in items]}


def _lookup_record(arguments: JsonObject) -> JsonValue:
    record = _RECORDS.get(require_string(arguments["id"]))
    return {"found": record is not None, "record": deepcopy(record)}


@dataclass(frozen=True)
class ToolSpec:
    description: str
    parameters: JsonObject
    handler: Callable[[JsonObject], JsonValue]


TOOL_REGISTRY: dict[str, ToolSpec] = {
    "convert_length": ToolSpec(
        "Convert a nonnegative length between mm, cm, m, and km; round to six decimal places.",
        object_schema(
            {
                "value": {"type": "number", "minimum": 0, "maximum": 1_000_000_000},
                "from_unit": {"type": "string", "enum": ["mm", "cm", "m", "km"]},
                "to_unit": {"type": "string", "enum": ["mm", "cm", "m", "km"]},
            },
            ("value", "from_unit", "to_unit"),
        ),
        _convert_length,
    ),
    "add_days": ToolSpec(
        "Add an integer number of days to a valid Gregorian date in YYYY-MM-DD format.",
        object_schema(
            {
                "date": {"type": "string", "pattern": r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$"},
                "days": {"type": "integer", "minimum": -3650, "maximum": 3650},
            },
            ("date", "days"),
        ),
        _add_days,
    ),
    "calculate_total": ToolSpec(
        "Sum unit_price times quantity; round the final total to cents using decimal half-even.",
        object_schema(
            {
                "items": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 20,
                    "items": object_schema(
                        {
                            "unit_price": {"type": "number", "minimum": 0, "maximum": 10000},
                            "quantity": {"type": "integer", "minimum": 1, "maximum": 10000},
                        },
                        ("unit_price", "quantity"),
                    ),
                }
            },
            ("items",),
        ),
        _calculate_total,
    ),
    "filter_catalog": ToolSpec(
        "Filter the fixed catalog by category and inclusive max_price. Sort by price then id "
        "unless sort_by is id. Catalog: book-1/books/12.5, book-2/books/20, "
        "gadget-1/electronics/35, gadget-2/electronics/35.",
        object_schema(
            {
                "category": {"type": "string", "enum": ["books", "electronics"]},
                "max_price": {"type": "number", "minimum": 0, "maximum": 1_000_000},
                "sort_by": {"type": "string", "enum": ["price", "id"], "default": "price"},
            },
            ("category", "max_price"),
        ),
        _filter_catalog,
    ),
    "lookup_record": ToolSpec(
        "Look up a fixed record: alpha has value 10, beta has value 25. "
        "Return found=false and record=null if the id does not exist.",
        object_schema({"id": {"type": "string", "minLength": 1, "maxLength": 64}}, ("id",)),
        _lookup_record,
    ),
}

_ENVELOPE = object_schema(
    {"name": {"type": ["string", "null"]}, "arguments": {"type": "object"}},
    ("name", "arguments"),
)


def tool_definitions(names: Sequence[str]) -> list[JsonObject]:
    if len(set(names)) != len(names):
        raise ValueError("duplicate available tool names")
    definitions: list[JsonObject] = []
    for name in names:
        if name not in TOOL_REGISTRY:
            raise ValueError(f"unknown available tool: {name}")
        spec = TOOL_REGISTRY[name]
        definitions.append(
            {"name": name, "description": spec.description, "parameters": deepcopy(spec.parameters)}
        )
    return definitions


def validate_call(value: JsonValue, available_tools: Sequence[str]) -> JsonObject:
    tool_definitions(available_tools)
    try:
        Draft202012Validator(_ENVELOPE).validate(value)
    except ValidationError as error:
        raise InvalidCall("invalid_schema", error.message) from error
    call = require_object(value)
    name = call["name"]
    arguments = require_object(call["arguments"])
    if name is None:
        if arguments:
            raise InvalidCall("invalid_schema", "a no-call response must have empty arguments")
        return call
    tool_name = require_string(name)
    if tool_name not in available_tools:
        raise InvalidCall("unknown_tool", f"tool is not available: {tool_name}")
    try:
        Draft202012Validator(TOOL_REGISTRY[tool_name].parameters).validate(arguments)
    except ValidationError as error:
        raise InvalidCall("invalid_schema", error.message) from error
    return call


def execute_call(value: JsonValue) -> JsonValue:
    call = validate_call(value, tuple(TOOL_REGISTRY))
    if call["name"] is None:
        raise ValueError("a no-call response is not executable")
    name = require_string(call["name"])
    return TOOL_REGISTRY[name].handler(require_object(call["arguments"]))
