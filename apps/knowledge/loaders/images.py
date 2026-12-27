"""Pictures: scans, charts and diagrams.

Text recognition always runs. A reasoner that can see (an LLM with vision) then writes a proper
description. Without one, simple layout rules recover chart values and the order of diagram labels.
"""

import io
import re
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path
from statistics import median

import numpy as np
import pytesseract
from django.core.files.base import ContentFile
from django.core.files.storage import default_storage
from langchain_core.documents import Document as Passage
from PIL import Image, UnidentifiedImageError

from apps.core.errors import UnreadableDocumentError
from apps.reasoning.base import ImageReading, Reasoner

_CHART_WORDS = re.compile(r"\b(?:chart|graph|plot|trend|histogram)\b", re.I)
_DIAGRAM_WORDS = re.compile(r"\b(?:diagram|schematic|flow|circuit|loop|architecture|topology)\b", re.I)
_VALUE = re.compile(r"^[$€£]?-?\d[\d,]*(?:\.\d+)?[%kKmM]?$")
_MIN_CONFIDENCE = 40
_MIN_CONFIDENCE_SHORT = 75  # arrowheads and corners tend to be read as one or two characters
_OCR_WIDTH = 1800
_LINE_LENGTH = 90  # pixels; longer than any stroke of a letter at this scale


@dataclass(frozen=True)
class Word:
    text: str
    left: int
    top: int
    width: int
    height: int
    line: tuple[int, ...]

    @property
    def x(self) -> float:
        return self.left + self.width / 2

    def overlaps(self, other: "Word") -> bool:
        across = min(self.left + self.width, other.left + other.width) - max(self.left, other.left)
        down = min(self.top + self.height, other.top + other.height) - max(self.top, other.top)
        return across > 0 and down > 0

    def continues(self, other: "Word") -> bool:
        gap = self.left - (other.left + other.width)
        return 0 <= gap < 1.5 * other.height and abs(self.top - other.top) < 0.5 * other.height


def _prepare(image: Image.Image) -> Image.Image:
    """Dark text on a light page, without the box outlines, arrows and table rules that look like characters."""
    pixels = np.asarray(image.convert("L")).copy()
    if np.median(pixels) < 128:  # light text on a dark slide
        pixels = 255 - pixels
    dark = pixels < 160
    for mask, target in ((dark, pixels), (dark.T, pixels.T)):  # rows, then columns
        for index in np.flatnonzero(mask.sum(axis=1) >= _LINE_LENGTH):
            edges = np.flatnonzero(np.diff(np.concatenate(([0], mask[index].astype(np.int8), [0]))))
            for start, stop in zip(edges[::2], edges[1::2], strict=True):
                if stop - start >= _LINE_LENGTH:
                    target[index, start:stop] = 255
    return Image.fromarray(pixels)


def recognise(image: Image.Image) -> list[Word]:
    """Words with their positions. Small pictures are enlarged first, which text recognition needs."""
    if image.width < _OCR_WIDTH:
        image = image.resize(
            (_OCR_WIDTH, round(image.height * _OCR_WIDTH / image.width)), Image.Resampling.LANCZOS
        )
    cleaned = _prepare(image)
    words: list[Word] = []
    # Mode 3 follows the layout of a page but skips labels inside drawings. Mode 11 finds scattered
    # text such as chart labels. Words that both modes see are kept once.
    for mode in (3, 11):
        page = pytesseract.image_to_data(cleaned, config=f"--psm {mode}", output_type=pytesseract.Output.DICT)
        columns = ("text", "conf", "left", "top", "width", "height", "block_num", "par_num", "line_num")
        for text, conf, left, top, width, height, *line in zip(*(page[c] for c in columns), strict=True):
            text = text.strip(" |_~=<>[]{}\u2014")
            letters = sum(c.isalnum() for c in text)
            if not letters or float(conf) < (_MIN_CONFIDENCE if letters > 2 else _MIN_CONFIDENCE_SHORT):
                continue
            word = Word(text, left, top, width, height, line=(mode, *line))
            others = [known for known in words if known.line[0] != mode]
            if any(word.overlaps(known) for known in others):
                continue
            # A word that only the second mode saw rejoins the line it continues.
            neighbour = next((known for known in others if word.continues(known)), None)
            words.append(replace(word, line=neighbour.line) if neighbour else word)
    return words


def as_lines(words: list[Word]) -> list[str]:
    lines: dict[tuple, list[Word]] = {}
    for word in words:
        lines.setdefault(word.line, []).append(word)
    ordered = sorted(lines.values(), key=lambda line: (line[0].top, line[0].left))
    return [" ".join(w.text for w in sorted(line, key=lambda w: w.left)) for line in ordered]


def _rows(words: list[Word]) -> list[list[Word]]:
    """Group words that sit at the same height, top to bottom."""
    if not words:
        return []
    tolerance = median(w.height for w in words) * 0.7
    rows: list[list[Word]] = []
    for word in sorted(words, key=lambda w: w.top):
        if rows and abs(word.top - rows[-1][0].top) <= tolerance:
            rows[-1].append(word)
        else:
            rows.append([word])
    return [sorted(row, key=lambda w: w.left) for row in rows]


def chart_values(words: list[Word]) -> list[str]:
    """Pair every value printed above a bar or point with the category label below it."""
    values = [w for w in words if _VALUE.match(w.text)]
    label_rows = [row for row in _rows(words) if len(row) >= 3 and not any(_VALUE.match(w.text) for w in row)]
    if not values or not label_rows:
        return []
    labels = max(label_rows, key=lambda row: row[0].top)
    reach = min(b.x - a.x for a, b in pairwise(labels)) / 2
    pairs = []
    for label in labels:
        # Numbers further away than half a column belong to a neighbour or to the vertical axis.
        above = [v for v in values if v.top < label.top and abs(v.x - label.x) < reach]
        if above:
            name = re.sub(r"^Q[lI]$", "Q1", label.text)  # a common misreading on quarterly charts
            pairs.append(f"{name}: {min(above, key=lambda v: abs(v.x - label.x)).text}")
    return pairs


def diagram_labels(words: list[Word]) -> list[str]:
    """Labels in reading order. Words that sit close together on a line form one label.

    Single characters are dropped: they are almost always corners and arrowheads.
    """
    labels = []
    for row in _rows(words):
        current = [row[0]]
        for previous, word in pairwise(row):
            if word.left - (previous.left + previous.width) < 1.2 * previous.height:
                current.append(word)
            else:
                labels.append(current)
                current = [word]
        labels.append(current)
    texts = [" ".join(w.text for w in label) for label in labels]
    return [text for text in texts if sum(c.isalnum() for c in text) > 1]


def read_picture(image: Image.Image, caption: str, reasoner: Reasoner) -> ImageReading:
    words = recognise(image)
    lines = as_lines(words)
    if seen := reasoner.read_image(as_png(image), "\n".join(lines)):
        return seen
    text = " ".join(lines)
    if _CHART_WORDS.search(caption) or _CHART_WORDS.search(text):
        values = chart_values(words)
        readable = (
            f"{caption or lines[0]}. Values shown in the chart: {'; '.join(values)}." if values else text
        )
        return ImageReading(kind="chart", description=readable)
    if _DIAGRAM_WORDS.search(caption) or (len(words) < 40 and _DIAGRAM_WORDS.search(text)):
        labels = ", ".join(diagram_labels(words))
        return ImageReading(
            kind="diagram", description=f"{caption}. Labels from left to right and top to bottom: {labels}."
        )
    return ImageReading(kind="image", description="\n".join(lines))


def as_png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def picture_passage(image: Image.Image, caption: str, reasoner: Reasoner, **location) -> Passage:
    """A searchable description plus a stored copy of the picture, so a vision model can look at it later."""
    reading = read_picture(image, caption, reasoner)
    asset = default_storage.save("assets/picture.png", ContentFile(as_png(image)))
    return Passage(reading.description, metadata={**location, "modality": reading.kind, "asset": asset})


def load_image(path: Path, title: str, reasoner: Reasoner) -> list[Passage]:
    try:
        with Image.open(path) as image:
            image.load()
            return [picture_passage(image, title, reasoner)]
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
        raise UnreadableDocumentError("The image cannot be opened.") from exc
