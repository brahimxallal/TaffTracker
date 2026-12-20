"""Find a working OpenCV camera without asking the user for an index."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any, Protocol


class _Capture(Protocol):
    def isOpened(self) -> bool: ...  # noqa: N802 - OpenCV name
    def read(self) -> tuple[bool, Any]: ...
    def release(self) -> None: ...


Opener = Callable[[str], _Capture]
DEFAULT_INDICES = tuple(str(index) for index in range(6))


def delivers_frames(capture: _Capture, frames: int = 3) -> bool:
    """True when the device opened and returned ``frames`` non-empty images."""
    if not capture.isOpened():
        return False
    for _ in range(frames):
        ok, image = capture.read()
        if not ok or image is None or getattr(image, "size", 0) == 0:
            return False
    return True


def find_camera(
    opener: Opener,
    preferred: str | None = None,
    candidates: Iterable[str] = DEFAULT_INDICES,
) -> str | None:
    """Return the first source that delivers frames, trying ``preferred`` first.

    ``preferred`` may be an index or a URL. ``"auto"`` or ``None`` skips it.
    """
    order: list[str] = []
    if preferred and preferred.strip().lower() != "auto":
        order.append(preferred.strip())
    order += [candidate for candidate in candidates if candidate not in order]
    for source in order:
        capture = opener(source)
        try:
            if delivers_frames(capture):
                return source
        finally:
            capture.release()
    return None


def opencv_opener(backend: str = "auto") -> Opener:
    import cv2

    flags = {
        "auto": cv2.CAP_ANY,
        "dshow": cv2.CAP_DSHOW,
        "msmf": cv2.CAP_MSMF,
        "ffmpeg": cv2.CAP_FFMPEG,
    }

    def open_source(source: str) -> _Capture:
        value: int | str = int(source) if source.isdigit() else source
        return cv2.VideoCapture(value, flags.get(backend, cv2.CAP_ANY))

    return open_source
