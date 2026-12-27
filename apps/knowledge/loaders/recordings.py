"""Audio and video: speech becomes a transcript, and text shown on screen is read from the frames."""

from collections.abc import Iterator
from pathlib import Path

import av
import numpy as np
from langchain_core.documents import Document as Passage
from PIL import Image

from apps.core.errors import UnreadableDocumentError
from apps.reasoning import encoders
from apps.reasoning.base import Reasoner

from .images import as_lines, recognise

_WINDOW_SECONDS = 30
_FRAME_INTERVAL = 2.0  # seconds between sampled frames
_MAX_FRAMES = 150
_SCENE_CHANGE = 0.01  # share of pixels that must differ, small enough to notice new text on a slide


def timestamp(seconds: float) -> str:
    return f"{int(seconds) // 60:02d}:{int(seconds) % 60:02d}"


def _transcribe(path: Path) -> list[tuple[float, float, str]]:
    """Speech in windows of about half a minute, as (start, end, text)."""
    segments, _ = encoders.speech_model().transcribe(str(path), beam_size=5, temperature=0.0)
    windows: list[tuple[float, float, str]] = []
    for segment in segments:
        if windows and segment.end - windows[-1][0] <= _WINDOW_SECONDS:
            start, _, text = windows[-1]
            windows[-1] = (start, segment.end, f"{text} {segment.text.strip()}")
        else:
            windows.append((segment.start, segment.end, segment.text.strip()))
    return windows


def _slides(path: Path) -> Iterator[tuple[float, Image.Image]]:
    """One frame per scene: frames are sampled, and those that look like the last one are skipped."""
    with av.open(str(path)) as container:
        if not container.streams.video:
            return
        duration = (container.duration or 0) / av.time_base
        interval = max(_FRAME_INTERVAL, duration / _MAX_FRAMES)
        next_sample, last = 0.0, None
        for frame in container.decode(video=0):
            if frame.time is None or frame.time < next_sample:
                continue
            next_sample = frame.time + interval
            image = frame.to_image()
            # Compare in colour: slides of equal brightness look identical in grey.
            thumbnail = np.asarray(image.resize((160, 90)), dtype=int)
            changed = 1.0 if last is None else (np.abs(thumbnail - last).max(axis=2) > 24).mean()
            if changed > _SCENE_CHANGE:
                last = thumbnail
                yield frame.time, image


def load_audio(path: Path, title: str, reasoner: Reasoner) -> list[Passage]:
    try:
        windows = _transcribe(path)
    except (av.FFmpegError, IndexError) as exc:
        raise UnreadableDocumentError("The recording cannot be decoded.") from exc
    return [_window_passage(start, end, text, "audio") for start, end, text in windows]


def load_video(path: Path, title: str, reasoner: Reasoner) -> list[Passage]:
    try:
        with av.open(str(path)) as container:
            has_sound = bool(container.streams.audio)
        windows = _transcribe(path) if has_sound else []
        slides = [(time, " / ".join(as_lines(recognise(image)))) for time, image in _slides(path)]
    except (av.FFmpegError, IndexError) as exc:
        raise UnreadableDocumentError("The video cannot be decoded.") from exc
    passages = [_window_passage(start, end, text, "video") for start, end, text in windows]
    passages += [
        _window_passage(time, time, f"Shown on screen at {timestamp(time)}: {text}", "video")
        for time, text in slides
        if text
    ]
    return passages


def _window_passage(start: float, end: float, text: str, modality: str) -> Passage:
    label = timestamp(start) if start == end else f"{timestamp(start)} to {timestamp(end)}"
    return Passage(
        text,
        metadata={"modality": modality, "start": round(start, 1), "end": round(end, 1), "section": label},
    )
