"""Gzip-compress web/portal.html and web/jsqr.min.js into include/wifi_portal_html.h."""

from __future__ import annotations

import gzip
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_HTML = ROOT / "web" / "portal.html"
SRC_JSQR = ROOT / "web" / "jsqr.min.js"
DST = ROOT / "include" / "wifi_portal_html.h"


def _emit_array(name: str, data: bytes, comment: str) -> list[str]:
    out = [
        f"/* {comment} */",
        f"#define {name}_LEN {len(data)}u",
        f"static const uint8_t {name}[] = {{",
    ]
    for i in range(0, len(data), 16):
        chunk = ", ".join(f"0x{b:02x}" for b in data[i : i + 16])
        out.append(f"    {chunk},")
    out.append("};")
    return out


def main() -> int:
    raw_html = SRC_HTML.read_bytes()
    gz_html = gzip.compress(raw_html, compresslevel=9, mtime=0)
    raw_jsqr = SRC_JSQR.read_bytes()
    gz_jsqr = gzip.compress(raw_jsqr, compresslevel=9, mtime=0)

    lines = ["#pragma once", "#include <stddef.h>", "#include <stdint.h>", ""]
    lines.extend(
        _emit_array(
            "WIFI_PORTAL_HTML_GZ",
            gz_html,
            f"Generated from web/portal.html ({len(raw_html)} B raw -> {len(gz_html)} B gzip)",
        )
    )
    lines.append("")
    lines.extend(
        _emit_array(
            "WIFI_PORTAL_JSQR_GZ",
            gz_jsqr,
            f"Generated from web/jsqr.min.js (Apache-2.0, {len(raw_jsqr)} B raw -> {len(gz_jsqr)} B gzip)",
        )
    )
    DST.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"Embedded portal.html ({len(raw_html)} B -> {len(gz_html)} B gz) + "
        f"jsqr.min.js ({len(raw_jsqr)} B -> {len(gz_jsqr)} B gz) -> {DST.name}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
