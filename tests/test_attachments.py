"""Tests of the attachments, without network or models."""

from types import SimpleNamespace

import pandas as pd
import pytest
import requests
from huggingface_hub.errors import GatedRepoError

from src import attachments
from src.tools.read_file import ReadFileTool, ReadTableTool


@pytest.fixture
def folder(tmp_path, monkeypatch):
    path = tmp_path / "attachments"
    path.mkdir()
    monkeypatch.setattr(attachments, "ATTACHMENTS_DIR", path)
    return path


def course_replies(monkeypatch, content=None):
    calls = []

    def raise_for_status():
        if content is None:
            raise requests.exceptions.HTTPError("404")

    def get(url, timeout):
        calls.append(url)
        return SimpleNamespace(content=content, raise_for_status=raise_for_status)

    monkeypatch.setattr(attachments.requests, "get", get)
    return calls


def test_file_from_course_is_downloaded_once(folder, monkeypatch):
    calls = course_replies(monkeypatch, b"data")
    path = attachments.fetch_attachment("t1", "../../a.txt")
    assert path == folder / "a.txt"
    assert path.read_bytes() == b"data"
    attachments.fetch_attachment("t1", "a.txt")
    assert len(calls) == 1


def test_dataset_is_used_when_the_course_has_no_file(folder, monkeypatch, tmp_path):
    course_replies(monkeypatch)
    source = tmp_path / "source"
    source.write_bytes(b"gaia")
    requested = []
    monkeypatch.setattr(
        attachments,
        "hf_hub_download",
        lambda repo, name, **k: requested.append(name) or str(source),
    )
    assert attachments.fetch_attachment("t1", "a.png").read_bytes() == b"gaia"
    assert requested == ["2023/validation/a.png"]


def test_gated_dataset_explains_what_to_do(folder, monkeypatch):
    course_replies(monkeypatch)

    def gated(*args, **kwargs):
        raise GatedRepoError("403", response=requests.Response())

    monkeypatch.setattr(attachments, "hf_hub_download", gated)
    with pytest.raises(attachments.AttachmentError, match="accept the conditions"):
        attachments.fetch_attachment("t1", "a.png")
    assert list(folder.iterdir()) == []


@pytest.mark.parametrize(
    "name, tool",
    [
        ("a.PNG", "analyze_image"),
        ("a.mp3", "analyze_audio"),
        ("a.xlsx", "read_table"),
        ("a.py", "read_file"),
    ],
)
def test_attachment_note_names_the_right_tool(folder, name, tool):
    assert attachments.describe_attachment(folder / name).endswith(f"tool {tool}]")


def test_read_file_only_reads_attachments(folder, tmp_path):
    (folder / "a.py").write_text("print(1)")
    (tmp_path / ".env").write_text("SECRET=1")
    tool = ReadFileTool()
    assert tool.forward(str(folder / "a.py")) == "print(1)"
    for path in (tmp_path / ".env", folder / ".." / ".env"):
        with pytest.raises(ValueError, match="Only the attached files"):
            tool.forward(str(path))


def test_read_table(folder):
    table = pd.DataFrame({" Item ": ["Burger", None], "Sales": [1.5, 2]})
    table.to_excel(folder / "one.xlsx", index=False)
    rows = ReadTableTool().forward(str(folder / "one.xlsx"))
    assert rows == [{"Item": "Burger", "Sales": 1.5}, {"Item": None, "Sales": 2.0}]
    assert type(rows[0]["Sales"]) is float

    with pd.ExcelWriter(folder / "two.xlsx") as writer:
        table.to_excel(writer, sheet_name="A", index=False)
        table.to_excel(writer, sheet_name="B", index=False)
    rows = ReadTableTool().forward(str(folder / "two.xlsx"))
    assert [r["_sheet"] for r in rows] == ["A", "A", "B", "B"]
