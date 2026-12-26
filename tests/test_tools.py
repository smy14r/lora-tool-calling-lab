import pytest

from reliable_tool_calling_lora.tools import InvalidCall, execute_call, tool_definitions


@pytest.mark.parametrize(
    ("name", "arguments", "expected"),
    [
        (
            "convert_length",
            {"value": 5, "from_unit": "km", "to_unit": "m"},
            {"value": 5000.0, "unit": "m"},
        ),
        (
            "add_days",
            {"date": "2024-02-28", "days": 1},
            {"date": "2024-02-29"},
        ),
        (
            "calculate_total",
            {"items": [{"unit_price": 0.1, "quantity": 3}, {"unit_price": 2.5, "quantity": 2}]},
            {"total": 5.3},
        ),
        (
            "filter_catalog",
            {"category": "books", "max_price": 15},
            {"items": [{"id": "book-1", "category": "books", "price": 12.5}]},
        ),
        (
            "lookup_record",
            {"id": "missing"},
            {"found": False, "record": None},
        ),
    ],
)
def test_tools_execute_documented_outcomes(name, arguments, expected):
    assert execute_call({"name": name, "arguments": arguments}) == expected


@pytest.mark.parametrize(
    ("call", "category"),
    [
        ({"name": "shell", "arguments": {}}, "unknown_tool"),
        (
            {"name": "add_days", "arguments": {"date": "2024-01-01", "days": True}},
            "invalid_schema",
        ),
        (
            {"name": "convert_length", "arguments": {"value": 1, "from_unit": "km"}},
            "invalid_schema",
        ),
        (
            {"name": "lookup_record", "arguments": {"id": "alpha", "path": "/tmp"}},
            "invalid_schema",
        ),
        ({"name": None, "arguments": {"id": "alpha"}}, "invalid_schema"),
        (
            {"name": "calculate_total", "arguments": {"items": []}},
            "invalid_schema",
        ),
    ],
)
def test_invalid_calls_are_rejected_before_execution(call, category):
    with pytest.raises(InvalidCall) as error:
        execute_call(call)
    assert error.value.category == category


def test_invalid_calendar_date_is_an_explicit_execution_error():
    with pytest.raises(ValueError, match="day"):
        execute_call({"name": "add_days", "arguments": {"date": "2024-02-30", "days": 1}})


def test_tool_definitions_expose_only_requested_tools():
    definitions = tool_definitions(("convert_length", "add_days"))
    assert [item["name"] for item in definitions] == ["convert_length", "add_days"]
    with pytest.raises(ValueError, match="unknown"):
        tool_definitions(("shell",))
