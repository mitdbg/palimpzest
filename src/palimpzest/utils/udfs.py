"""
This file collects a sample of useful UDFs to convert schemata.
"""

import io
from datetime import datetime

import pandas as pd
import requests

from palimpzest.constants import MAX_ROWS


def url_to_file(candidate: dict):
    """Function used to convert a DataRecord instance of URL to a File DataRecord."""
    url = candidate["url"]
    filename = url.split("/")[-1]
    timestamp = datetime.now().isoformat()
    try:
        contents = requests.get(url).content
    except Exception as e:
        print(f"Error fetching URL {url}: {e}")
        contents = b""

    return {"filename": filename, "timestamp": timestamp, "contents": contents}


def file_to_xls(candidate: dict):
    """Function used to convert a DataRecord instance of File to a XLSFile DataRecord."""
    with pd.ExcelFile(io.BytesIO(candidate["contents"]), engine="openpyxl") as xls:
        return {"number_sheets": len(xls.sheet_names), "sheet_names": xls.sheet_names}


def xls_to_tables(candidate: dict):
    """Function used to convert a DataRecord instance of XLSFile to a Table DataRecord."""
    xls_bytes = candidate["contents"]
    sheet_names = candidate["sheet_names"]

    records = []
    if not sheet_names:
        return records

    with pd.ExcelFile(io.BytesIO(xls_bytes), engine="openpyxl") as xls:
        for sheet_name in sheet_names:
            dataframe = xls.parse(sheet_name=sheet_name, nrows=MAX_ROWS)
            # DataFrame.values coerces integer IDs to floats alongside decimal columns.
            rows = [[str(x) for x in row] for row in dataframe.itertuples(index=False, name=None)]
            records.append(
                {
                    "rows": rows,
                    "filename": candidate["filename"],
                    "header": dataframe.columns.tolist(),
                    "name": candidate["filename"].split("/")[-1] + "_" + sheet_name,
                }
            )

    return records
