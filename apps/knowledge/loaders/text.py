"""Markdown, plain text and CSV."""

import csv
import re
from collections.abc import Sequence
from pathlib import Path

from langchain_core.documents import Document as Passage
from langchain_text_splitters import MarkdownHeaderTextSplitter

from apps.core.errors import UnreadableDocumentError
from apps.reasoning.base import Reasoner

_TABLE = re.compile(r"(?:^\|.*\|[ \t]*$\n?){3,}", re.M)
_ROWS_PER_PASSAGE = 12


def table_passages(rows: Sequence[Sequence[str | None]], **metadata) -> list[Passage]:
    """Write each row as "Column: value" pairs, so that a row still makes sense on its own."""
    header, *body = [[(cell or "").replace("\n", " ").strip() for cell in row] for row in rows if any(row)]
    lines = [
        "; ".join(f"{name}: {value}" for name, value in zip(header, row, strict=False) if value) + "."
        for row in body
    ]
    return [
        Passage("\n".join(lines[i : i + _ROWS_PER_PASSAGE]), metadata={**metadata, "modality": "table"})
        for i in range(0, len(lines), _ROWS_PER_PASSAGE)
    ]


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise UnreadableDocumentError("The file is not valid UTF-8 text.") from exc


def load_markdown(path: Path, title: str, reasoner: Reasoner) -> list[Passage]:
    splitter = MarkdownHeaderTextSplitter([("#", "h1"), ("##", "h2"), ("###", "h3")], strip_headers=True)
    passages = []
    for part in splitter.split_text(read_text(path)):
        section = " > ".join(part.metadata[level] for level in ("h2", "h3") if level in part.metadata)
        for table in _TABLE.findall(part.page_content):
            rows = [
                [cell.strip() for cell in line.strip().strip("|").split("|")]
                for line in table.strip().splitlines()
            ]
            passages += table_passages([rows[0], *rows[2:]], section=section)
        prose = _TABLE.sub("", part.page_content).strip()
        passages.append(Passage(prose, metadata={"section": section, "modality": "text"}))
    return passages


def load_plain_text(path: Path, title: str, reasoner: Reasoner) -> list[Passage]:
    return [Passage(read_text(path), metadata={"modality": "text"})]


def load_csv(path: Path, title: str, reasoner: Reasoner) -> list[Passage]:
    rows = list(csv.reader(read_text(path).splitlines()))
    return table_passages(rows) if len(rows) > 1 else []
