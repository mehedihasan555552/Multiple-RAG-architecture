"""Turn a file of any supported format into text passages that remember where they came from."""

from collections.abc import Callable
from pathlib import Path

from langchain_core.documents import Document as Passage

from apps.core.errors import UnsupportedDocumentError
from apps.reasoning.base import Reasoner

from .images import load_image
from .pdf import load_pdf
from .recordings import load_audio, load_video
from .text import load_csv, load_markdown, load_plain_text

# Every loader takes the path, the document title and the reasoner that may describe pictures.
Loader = Callable[[Path, str, Reasoner], list[Passage]]

LOADERS: dict[str, Loader] = {
    ".md": load_markdown,
    ".txt": load_plain_text,
    ".csv": load_csv,
    ".pdf": load_pdf,
    **dict.fromkeys((".png", ".jpg", ".jpeg"), load_image),
    **dict.fromkeys((".mp3", ".wav", ".m4a"), load_audio),
    **dict.fromkeys((".mp4", ".mov"), load_video),
}


def load_file(path: Path, title: str, reasoner: Reasoner) -> list[Passage]:
    loader = LOADERS.get(path.suffix.lower())
    if loader is None:
        supported = ", ".join(sorted(LOADERS))
        raise UnsupportedDocumentError(
            f'Files of type "{path.suffix}" are not supported. Use one of: {supported}.'
        )
    return [passage for passage in loader(path, title, reasoner) if passage.page_content.strip()]
