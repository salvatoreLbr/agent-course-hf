from pathlib import Path

import pandas as pd
from smolagents.tools import Tool

from src import attachments
from src.tools.text_view import view_text


def resolve_attachment(file_path: str) -> Path:
    """
    Only accept files in the attachments folder: a malicious web page must not be able to
    trick the agent into reading other files, such as the .env with the keys.
    """
    folder = attachments.ATTACHMENTS_DIR.resolve()
    path = Path(file_path).resolve()
    if not path.is_relative_to(folder):
        raise ValueError(f"Only the attached files in {folder} can be read")
    if not path.is_file():
        raise ValueError(f"File not found: {file_path}")
    return path


class ReadFileTool(Tool):
    name = "read_file"
    description = (
        "Reads an attached text file (e.g. .txt, .py, .json, .md). Source code is "
        "returned, not executed."
    )
    inputs = {
        "file_path": {"type": "string", "description": "Path of the attached file."},
        "page": {
            "type": "integer",
            "description": "Which page of a long text to read, starting from 1.",
            "nullable": True,
        },
        "find": {
            "type": "string",
            "description": "Return only the passages containing this word or phrase.",
            "nullable": True,
        },
    }
    output_type = "string"

    def forward(
        self, file_path: str, page: int | None = None, find: str | None = None
    ) -> str:
        data = resolve_attachment(file_path).read_bytes()
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as e:
            raise ValueError("This file is not text: use another tool") from e
        return view_text(text, page or 1, find)

    def __init__(self, *args, **kwargs):
        self.is_initialized = False


class ReadTableTool(Tool):
    name = "read_table"
    description = (
        "Reads an attached spreadsheet (.xlsx, .csv, .tsv) and returns its rows as a "
        "list of dictionaries {column: value}, ready for calculations in Python. With "
        "several sheets, each row also has the key '_sheet'. Print the first rows to "
        "see the columns, then compute on the whole list."
    )
    inputs = {
        "file_path": {"type": "string", "description": "Path of the attached file."}
    }
    output_type = "array"

    def forward(self, file_path: str) -> list:
        path = resolve_attachment(file_path)
        suffix = path.suffix.lower()
        if suffix == ".xlsx":
            sheets = pd.read_excel(path, sheet_name=None)
        elif suffix in (".csv", ".tsv"):
            sheets = {"": pd.read_csv(path, sep="\t" if suffix == ".tsv" else ",")}
        else:
            raise ValueError(f"{suffix} is not a spreadsheet: use read_file")

        rows = []
        for name, table in sheets.items():
            table.columns = [str(c).strip() for c in table.columns]
            # Empty cells as None; tolist() converts numbers to Python types
            table = table.astype(object).where(table.notna(), None)
            for values in table.to_numpy(dtype=object).tolist():
                row = dict(zip(table.columns, values, strict=True))
                rows.append({"_sheet": name, **row} if len(sheets) > 1 else row)
        return rows

    def __init__(self, *args, **kwargs):
        self.is_initialized = False
