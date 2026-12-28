"""Load wifi_secrets.env and inject WIFI defines directly as build flags.

PlatformIO resolves ${sysenv.*} before pre-scripts run, so os.environ.setdefault
is too late.  Instead, parse the .env file and append -D flags via the SCons env.
"""

import hashlib
import json
import os
from pathlib import Path

Import("env")  # noqa: F821  — injected by PlatformIO SCons
project_dir = Path(env.subst("$PROJECT_DIR"))  # noqa: F821
env_file = project_dir / "wifi_secrets.env"
secrets: dict[str, str] = {}
if env_file.exists():
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, _, value = line.partition("=")
        if key and value:
            secrets[key.strip()] = value.strip()
            # Also set in os.environ for any other scripts that might need it
            os.environ.setdefault(key.strip(), value.strip())

# Inject -D flags directly — this runs AFTER platformio.ini is parsed,
# so it overrides the empty ${sysenv.*} expansions.
ssid = secrets.get("TAFFF_WIFI_SSID", os.environ.get("TAFFF_WIFI_SSID", ""))
pw = secrets.get("TAFFF_WIFI_PASS", os.environ.get("TAFFF_WIFI_PASS", ""))
if ssid:
    env.Append(CPPDEFINES=[("CONFIG_TAFFF_WIFI_SSID", '\\"' + ssid + '\\"')])  # noqa: F821
if pw:
    env.Append(CPPDEFINES=[("CONFIG_TAFFF_WIFI_PASS", '\\"' + pw + '\\"')])  # noqa: F821

for env_key, define_name in (
    ("TAFFF_WIFI_STATIC_IP", "CONFIG_TAFFF_WIFI_STATIC_IP"),
    ("TAFFF_WIFI_GATEWAY", "CONFIG_TAFFF_WIFI_GATEWAY"),
    ("TAFFF_WIFI_NETMASK", "CONFIG_TAFFF_WIFI_NETMASK"),
    ("TAFFF_WIFI_DNS", "CONFIG_TAFFF_WIFI_DNS"),
    ("TAFFF_OTA_TOKEN", "CONFIG_TAFFF_OTA_TOKEN"),
):
    value = secrets.get(env_key, os.environ.get(env_key, ""))
    if value:
        env.Append(CPPDEFINES=[(define_name, '\\"' + value + '\\"')])  # noqa: F821

ota_token = secrets.get("TAFFF_OTA_TOKEN", os.environ.get("TAFFF_OTA_TOKEN", ""))


def _write_ota_meta(source, target, env):  # noqa: ARG001
    """Stamp non-secret build metadata next to firmware.bin so ota_upload.py
    refuses to flash a credential-free verification binary over Wi-Fi."""
    bin_path = Path(env.subst("$BUILD_DIR")) / "firmware.bin"
    if not bin_path.exists():
        return
    meta = {
        "wifi_configured": bool(ssid),
        "ota_auth_configured": bool(ota_token),
        "firmware_sha256": hashlib.sha256(bin_path.read_bytes()).hexdigest(),
    }
    (bin_path.parent / "ota_build_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )


env.AddPostAction("$BUILD_DIR/${PROGNAME}.bin", _write_ota_meta)  # noqa: F821
env.AddPostAction("buildprog", _write_ota_meta)  # noqa: F821
