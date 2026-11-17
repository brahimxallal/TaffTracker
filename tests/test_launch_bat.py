from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest


def _label_block(content: str, label: str, next_label: str) -> str:
    start = content.index(f"\n:{label}\n")
    end = content.index(f"\n:{next_label}\n", start)
    return content[start:end]


@pytest.mark.unit
def test_launch_batch_internal_call_labels_exist() -> None:
    launch_path = Path("launch.bat")
    content = launch_path.read_text(encoding="utf-8")

    called_labels = set(re.findall(r"(?im)^\s*call\s+:([a-z0-9_]+)\b", content))
    defined_labels = set(re.findall(r"(?im)^\s*:([a-z0-9_]+)\b", content))

    missing = sorted(called_labels - defined_labels)

    assert missing == []


@pytest.mark.unit
def test_launch_batch_does_not_use_broken_check_engine_call() -> None:
    content = Path("launch.bat").read_text(encoding="utf-8")

    assert "call :check_engine" not in content


@pytest.mark.unit
def test_launch_batch_keeps_crlf_line_endings_for_cmd() -> None:
    data = Path("launch.bat").read_bytes()

    assert data.count(b"\n") == data.count(b"\r\n")


@pytest.mark.unit
def test_launch_batch_prefers_project_venv_over_active_virtualenv() -> None:
    content = Path("launch.bat").read_text(encoding="utf-8")

    project_venv = 'if exist "%ROOT%.venv\\Scripts\\python.exe"'
    active_venv = "else if defined VIRTUAL_ENV"

    assert project_venv in content
    assert active_venv in content
    assert content.index(project_venv) < content.index(active_venv)


@pytest.mark.unit
def test_quick_launch_uses_engine_compatibility_check() -> None:
    content = Path("launch.bat").read_text(encoding="utf-8")
    quick_track = _label_block(content, "quick_track", "qt_launch")

    assert 'call :prompt_engine_ready "%QT_TARGET%" "%QT_ENGINE%"' in quick_track
    assert 'scripts\\export_engines.py" --target %QT_TARGET%' not in quick_track


@pytest.mark.unit
def test_prompt_engine_ready_verifies_existing_engine_deserializes() -> None:
    content = Path("launch.bat").read_text(encoding="utf-8")
    prompt_engine_ready = _label_block(content, "prompt_engine_ready", "select_mode")

    assert 'call :verify_engine_compatible "%~2"' in prompt_engine_ready
    assert "TRTEngine" in content


def test_scrcpy_preview_has_direct_and_menu_entry_points() -> None:
    content = Path("launch.bat").read_text(encoding="utf-8")
    direct = 'if /i "%~1"=="scrcpy" goto :scrcpy_direct'
    assert direct in content
    assert content.index(direct) < content.index('set "PROJECT_PYTHON=')
    assert 'if "%MC%"=="9" goto :scrcpy_menu' in content
    for label, next_label in (("scrcpy_direct", "scrcpy_menu"), ("scrcpy_menu", "scrcpy_preview")):
        assert "call :scrcpy_preview" in _label_block(content, label, next_label)


def test_scrcpy_preview_only_opens_wireless_rear_camera() -> None:
    content = Path("launch.bat").read_text(encoding="utf-8")
    preview = _label_block(content, "scrcpy_preview", "exit_clean")
    for option in (
        "--select-tcpip",
        "--video-source=camera",
        "--camera-facing=back",
        "--camera-size=1280x720",
        "--camera-fps=30",
        "--video-codec=h264",
        "--video-bit-rate=4M",
        "--video-buffer=0",
        "--no-audio",
        "--no-control",
    ):
        assert option in preview
    assert ".codex_tools" in preview and "adb.exe" in preview
    assert "src.main" not in preview and "--record" not in preview


@pytest.mark.skipif(os.name != "nt", reason="Windows launcher")
def test_direct_preview_reports_missing_scrcpy_without_tracker_dependencies(tmp_path: Path) -> None:
    checkout = tmp_path / "preview only"
    checkout.mkdir()
    (checkout / "launch.bat").write_bytes(Path("launch.bat").read_bytes())
    system32 = Path(os.environ["SystemRoot"]) / "System32"
    result = subprocess.run(
        [str(system32 / "cmd.exe"), "/d", "/c", "launch.bat", "scrcpy"],
        cwd=checkout,
        env={**os.environ, "PATH": str(system32)},
        input="",
        capture_output=True,
        text=True,
        timeout=8,
    )
    assert result.returncode == 1
    assert "scrcpy was not found" in result.stdout
