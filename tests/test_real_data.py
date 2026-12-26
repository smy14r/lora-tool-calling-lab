import json
from pathlib import Path

import pytest
from openpyxl import Workbook

from reliable_tool_calling_lora.evaluation import evaluate_case, load_cases
from reliable_tool_calling_lora.real_data import (
    HEADERS,
    RetailLine,
    build_uci,
    invoice_cases,
    read_invoices,
    write_uci,
)


def workbook(path, rows, headers=HEADERS):
    book = Workbook()
    sheet = book.active
    sheet.append(headers)
    for row in rows:
        sheet.append(row)
    book.save(path)
    book.close()


def line(invoice, quantity=2, price=1.25, description="GIFT"):
    return [invoice, "P1", description, quantity, None, price, 99999, "UK"]


def test_invalid_line_rejects_whole_invoice_and_preserves_valid_multiplicity(tmp_path):
    source = tmp_path / "source.xlsx"
    workbook(
        source,
        [
            line("100001"),
            line("100001", quantity=-1),
            line("C100002"),
            line("100003", price=0),
            line("100004", price=None),
            line("100005"),
            line("100005"),
            line("100006", quantity=1.5),
            *[line("100007") for _ in range(6)],
        ],
    )
    invoices, counts = read_invoices(source)
    assert len(invoices) == 1
    assert len(invoices[0]) == 2
    assert [item.row for item in invoices[0]] == [7, 8]
    assert counts["rows_cancelled"] == 1
    assert counts["invoices_with_invalid_lines"] == 4
    assert counts["invoices_outside_one_to_five_lines"] == 1


def test_real_values_and_missing_price_pairs_are_reproducible_and_private(tmp_path):
    source = tmp_path / "source.xlsx"
    workbook(source, [line("100001"), line("100002", price=2.75)])
    groups, audit = build_uci(source, [], count=2)
    assert (groups, audit) == build_uci(source, [], count=2)
    for complete, missing in zip(*groups.values(), strict=True):
        assert complete.family_id == missing.family_id
        assert complete.split == missing.split == "test"
        assert evaluate_case(complete, json.dumps(complete.reference_call))["execution_success"]
        assert evaluate_case(missing, json.dumps(missing.reference_call))["no_call_correct"]
        assert "unit_price" not in missing.request
        assert "99999" not in complete.request
        assert "CustomerID" not in json.dumps(audit)
    prior = groups["complete_totals"][:1]
    selected, counts = build_uci(source, prior, count=1)
    assert selected["complete_totals"][0].reference_call != prior[0].reference_call
    assert counts["counts"]["selection_rejected_prior_or_internal_overlap"] == 1
    with pytest.raises(ValueError, match="need 2"):
        build_uci(source, prior, count=2)


def test_independent_reference_uses_half_even_pennies():
    complete, _ = invoice_cases(
        [
            RetailLine(2, "FIRST", 1, 0.005),
            RetailLine(3, "SECOND", 2, 0.01),
        ],
        0,
    )
    assert complete.expected_result == {"total": 0.02}
    assert evaluate_case(complete, json.dumps(complete.reference_call))["execution_success"]


def test_manifest_matches_outputs_and_cannot_overwrite(tmp_path):
    source = tmp_path / "source.xlsx"
    workbook(source, [line("100001", price=9.43)])
    prior_data = Path(__file__).resolve().parents[1] / "data"
    output = tmp_path / "selected"
    write_uci(source, prior_data, output, count=1)
    assert len(load_cases(output / "complete_totals.jsonl")) == 1
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["prior_cases_reviewed"] == 545
    assert manifest["audit"]["provenance"][0]["source_xlsx_rows"] == [2]
    with pytest.raises(FileExistsError):
        write_uci(source, prior_data, output, count=1)


def test_changed_source_columns_fail_explicitly(tmp_path):
    source = tmp_path / "source.xlsx"
    workbook(source, [line("100001")], headers=tuple(reversed(HEADERS)))
    with pytest.raises(ValueError, match="columns"):
        read_invoices(source)
