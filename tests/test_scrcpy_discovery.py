from __future__ import annotations

from src.capture import scrcpy


def test_tools_can_be_discovered_beside_scrcpy_on_path(tmp_path, monkeypatch):
    directory = tmp_path / "installed-scrcpy"
    directory.mkdir()
    binary = directory / "scrcpy.exe"
    binary.touch()
    adb = directory / "adb.exe"
    adb.touch()
    server = directory / "scrcpy-server"
    server.touch()
    monkeypatch.setattr(
        scrcpy.shutil, "which", lambda name: str(binary) if name == "scrcpy" else None
    )
    monkeypatch.delenv("SCRCPY_SERVER_PATH", raising=False)
    resolved_adb, resolved_server = scrcpy.resolve_scrcpy_tools(
        scrcpy.ScrcpyRuntimeConfig(scrcpy_dir="")
    )
    assert resolved_adb == str(adb)
    assert resolved_server == server


def test_explicit_directory_takes_precedence_over_path(tmp_path, monkeypatch):
    explicit = tmp_path / "explicit"
    explicit.mkdir()
    (explicit / "adb.exe").touch()
    (explicit / "scrcpy-server").touch()
    monkeypatch.setattr(scrcpy.shutil, "which", lambda name: str(tmp_path / "other" / name))
    resolved_adb, resolved_server = scrcpy.resolve_scrcpy_tools(
        scrcpy.ScrcpyRuntimeConfig(scrcpy_dir=str(explicit))
    )
    assert resolved_adb == str(explicit / "adb.exe")
    assert resolved_server == explicit / "scrcpy-server"
