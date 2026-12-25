#!/usr/bin/env python3
"""Display a local scannable QR window for the iPhone Safari WebRTC pairing URL.

Reads the private URL file written by `taff-tracker --phone-rtc-web-url-out`,
renders a crisp QR code locally via OpenCV, deletes the temporary URL file,
and never prints the URL, IP address, or invite token to stdout/stderr.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np


def main() -> int:
    if len(sys.argv) < 2:
        return 2
    url_path = Path(sys.argv[1])
    since = float(sys.argv[2]) if len(sys.argv) >= 3 else 0.0
    deadline = time.monotonic() + 60.0
    url = ""
    while time.monotonic() < deadline:
        if url_path.exists():
            try:
                st = url_path.stat()
                if st.st_mtime >= since - 1.0 and st.st_size > 10:
                    url = url_path.read_text(encoding="utf-8").strip()
                    if url.startswith("https://"):
                        break
            except OSError:
                pass
        time.sleep(0.15)
    if not url:
        return 0
    try:
        url_path.unlink(missing_ok=True)
    except OSError:
        pass

    enc = cv2.QRCodeEncoder_create()
    qr = enc.encode(url)
    # Add 4-module white quiet zone and upscale cleanly for phone cameras.
    padded = cv2.copyMakeBorder(qr, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
    size = 440
    img = cv2.resize(padded, (size, size), interpolation=cv2.INTER_NEAREST)
    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    canvas = np.full((size + 68, size, 3), 255, dtype=np.uint8)
    canvas[:size, :size] = bgr
    cv2.putText(
        canvas,
        "Scan with Phone Camera -> Browser",
        (24, size + 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Press Q / Esc or close X after opening",
        (36, size + 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (90, 90, 90),
        1,
        cv2.LINE_AA,
    )
    win = "TAFF Phone WebRTC Pairing QR"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setWindowProperty(win, cv2.WND_PROP_TOPMOST, 1)
    cv2.imshow(win, canvas)
    t_end = time.monotonic() + 300.0
    while time.monotonic() < t_end:
        k = cv2.waitKey(100) & 0xFF
        if k in (27, ord("q"), ord("Q")):
            break
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    if os.environ.get("TAFF_NO_QR_WINDOW"):
        raise SystemExit(0)
    raise SystemExit(main())
