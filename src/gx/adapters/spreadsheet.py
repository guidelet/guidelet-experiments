"""Spreadsheet formatting adapter; strings are never interpreted as formulas."""

import json
from pathlib import Path

import xlsxwriter

from gx.catalog import COLUMNS, JSON_COLUMNS
from gx.ports import Json


def export_xlsx(rows: dict[str, Json], path: Path) -> None:
    with xlsxwriter.Workbook(
        str(path), {"strings_to_formulas": False, "strings_to_urls": False}
    ) as book:
        sheet = book.add_worksheet("Runs")
        header = book.add_format({"bold": True, "bg_color": "#17365D", "font_color": "white"})
        sheet.write_row(0, 0, COLUMNS, header)
        sheet.freeze_panes(1, 3)
        sheet.set_column(0, 0, 34)
        sheet.set_column(1, 2, 24)
        sheet.set_column(3, 3, 34)
        sheet.set_column(4, len(COLUMNS) - 1, 40)
        for index, run_id in enumerate(sorted(rows), start=1):
            record = rows[run_id]
            for column, name in enumerate(COLUMNS):
                value = record.get(name, "")
                if name in JSON_COLUMNS:
                    value = json.dumps(value, sort_keys=True, ensure_ascii=False)
                text = str(value)
                if len(text) > 32767:
                    raise ValueError(
                        f"Cell exceeds Excel limit: {run_id}.{name}; full value preserved in CSV"
                    )
                sheet.write_string(index, column, text)
        sheet.autofilter(0, 0, len(rows), len(COLUMNS) - 1)
