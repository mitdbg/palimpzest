import io

import pytest

from palimpzest.constants import MAX_ROWS
from palimpzest.utils.udfs import file_to_xls, xls_to_tables


def test_mixed_numeric_columns_preserve_integer_ids():
    workbook = pytest.importorskip("openpyxl").Workbook()
    sheet = workbook.active
    sheet.title = "Prices"
    sheet.append(["id", "price"])
    for i in range(MAX_ROWS + 2):
        sheet.append([100 + i, 2.5])
    workbook.create_sheet("Empty")
    content = io.BytesIO()
    workbook.save(content)

    file = {"filename": "reports/prices.xlsx", "contents": content.getvalue()}
    metadata = file_to_xls(file)
    prices, empty = xls_to_tables({**file, **metadata})

    assert prices["name"] == "prices.xlsx_Prices"
    assert prices["header"] == ["id", "price"]
    assert prices["rows"] == [[str(100 + i), "2.5"] for i in range(MAX_ROWS)]
    assert empty["rows"] == []
