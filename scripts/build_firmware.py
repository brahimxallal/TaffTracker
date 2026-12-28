"""Compile the firmware without loading local Wi-Fi credentials or flashing hardware."""

from __future__ import annotations

import argparse
import configparser
import os
import subprocess
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1] / "firmware" / "esp32s3_gimbal"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pio", default="pio", help="PlatformIO executable (version 6.2.0)")
    args = parser.parse_args(argv)
    config = configparser.ConfigParser(interpolation=None)
    config.read(PROJECT / "platformio.ini", encoding="utf-8")
    if "platformio" not in config:
        config["platformio"] = {}
    # Isolate credential-free verification outputs so they NEVER overwrite
    # the real Wi-Fi-configured .pio/build/esp32s3/firmware.bin used for OTA.
    config["platformio"]["build_dir"] = ".pio/verify-build"
    config["env:esp32s3"]["extra_scripts"] = ""
    destination = PROJECT / ".pio" / "verification-platformio.ini"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as stream:
        config.write(stream)
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("TAFFF_WIFI_", "TAFFF_OTA_"))
    }
    environment.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    if os.name == "nt":
        environment["PLATFORMIO_CORE_DIR"] = r"C:\PIO"
    return subprocess.run(
        [
            args.pio,
            "run",
            "--project-dir",
            str(PROJECT),
            "--project-conf",
            str(destination),
            "-e",
            "esp32s3",
        ],
        env=environment,
        check=False,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
