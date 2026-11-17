"""Generate the synthetic 12-second MJPG input used for playback comparisons."""

import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np


def make_clip(path: Path) -> None:
    if path.suffix.lower() != ".avi":
        raise ValueError("Use an .avi filename for the MJPG fixture")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb"):
        pass
    try:
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 480))
        try:
            if not writer.isOpened():
                raise RuntimeError("OpenCV could not open its MJPG writer")
            for index in range(360):
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(
                    frame,
                    f"{index:04d}",
                    (165, 245),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    2.5,
                    (245, 245, 245),
                    5,
                    cv2.LINE_AA,
                )
                x = (index * 7) % (640 - 36)
                cv2.rectangle(frame, (x, 350), (x + 34, 385), (165, 215, 70), -1)
                writer.write(frame)
        finally:
            writer.release()
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("videos/pacing-numbered-30fps.avi"))
    path = parser.parse_args().output
    make_clip(path)
    with path.open("rb") as handle:
        print(hashlib.file_digest(handle, "sha256").hexdigest(), path)


if __name__ == "__main__":
    main()
