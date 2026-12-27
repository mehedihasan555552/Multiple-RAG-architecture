"""PDF: running text, tables, embedded figures and pages that are only a scan."""

import re
from itertools import pairwise
from pathlib import Path
from statistics import median

import pdfplumber
from langchain_core.documents import Document as Passage
from pdfplumber.page import Page
from pdfplumber.utils.exceptions import PdfminerException

from apps.core.errors import UnreadableDocumentError
from apps.reasoning.base import Reasoner

from .images import as_lines, picture_passage, recognise
from .text import table_passages

_MAX_PAGES = 200
_CAPTION = re.compile(r"^(?:Figure|Fig\.|Table|Chart|Diagram)\s*\d*[.:]?\s", re.I)
_RENDER_DPI = 300
_MIN_FIGURE_SIZE = 60  # points; smaller pictures are logos and bullets


def load_pdf(path: Path, title: str, reasoner: Reasoner) -> list[Passage]:
    passages: list[Passage] = []
    section = ""
    try:
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages[:_MAX_PAGES]:
                if page.extract_text().strip():
                    found, section = _read_page(page, section, title, reasoner)
                    passages += found
                elif page.images:
                    passages.append(_read_scan(page))
    except PdfminerException as exc:
        raise UnreadableDocumentError(
            "The PDF cannot be opened. It may be damaged or password protected."
        ) from exc
    return passages


def _read_scan(page: Page) -> Passage:
    words = recognise(page.to_image(resolution=_RENDER_DPI).original)
    return Passage("\n".join(as_lines(words)), metadata={"modality": "image", "page": page.page_number})


def _read_page(page: Page, section: str, title: str, reasoner: Reasoner) -> tuple[list[Passage], str]:
    tables = page.find_tables()
    boxes = [table.bbox for table in tables]
    outside = page.filter(lambda o: not any(_inside(o, box) for box in boxes))
    lines = outside.extract_text_lines(return_chars=True)
    captions = [line for line in lines if _CAPTION.match(line["text"])]
    location = {"page": page.page_number}

    passages, section = _read_text([line for line in lines if line not in captions], section, location)
    for table in tables:
        caption = _nearest_caption(captions, table.bbox)
        passages += table_passages(table.extract(), section=caption or section, **location)
    for figure in page.images:
        box = (
            max(figure["x0"], 0),
            max(figure["top"], 0),
            min(figure["x1"], page.width),
            min(figure["bottom"], page.height),
        )
        if min(box[2] - box[0], box[3] - box[1]) < _MIN_FIGURE_SIZE:
            continue
        caption = _nearest_caption(captions, box)
        image = page.crop(box).to_image(resolution=_RENDER_DPI).original
        passages.append(
            picture_passage(image, caption or title, reasoner, section=caption or section, **location)
        )
    return passages, section


def _read_text(lines: list[dict], section: str, location: dict) -> tuple[list[Passage], str]:
    """Rejoin wrapped lines into paragraphs. Lines set in a clearly larger font start a new section."""
    if not lines:
        return [], section
    body_size = median(char["size"] for line in lines for char in line["chars"])
    passages: list[Passage] = []
    paragraphs: list[str] = []

    def flush():
        if paragraphs:
            metadata = {**location, "section": section, "modality": "text"}
            passages.append(Passage("\n".join(paragraphs), metadata=metadata))
            paragraphs.clear()

    for previous, line in pairwise([None, *lines]):
        if median(char["size"] for char in line["chars"]) > 1.12 * body_size:
            flush()
            section = line["text"].strip()
            continue
        gap = line["top"] - previous["bottom"] if previous else 0
        height = line["bottom"] - line["top"]
        if paragraphs and gap < 0.8 * height:
            paragraphs[-1] += f" {line['text'].strip()}"
        else:
            paragraphs.append(line["text"].strip())
    flush()
    return passages, section


def _inside(obj: dict, box: tuple[float, float, float, float]) -> bool:
    x, y = (obj["x0"] + obj["x1"]) / 2, (obj["top"] + obj["bottom"]) / 2
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def _nearest_caption(captions: list[dict], box: tuple[float, float, float, float]) -> str:
    """The caption printed directly above or below a table or figure."""
    distance = lambda c: min(abs(c["top"] - box[3]), abs(box[1] - c["bottom"]))  # noqa: E731
    nearest = min(captions, key=distance, default=None)
    return nearest["text"].strip() if nearest and distance(nearest) < 40 else ""
