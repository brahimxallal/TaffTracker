"""The local and CI verifier must run the same checks and propagate failures."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path


def _load_check():
    path = Path(__file__).resolve().parents[1] / "scripts" / "check.py"
    spec = importlib.util.spec_from_file_location("repository_check", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_default_checks_include_all_software_tests(monkeypatch):
    check = _load_check()
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(check.subprocess, "run", run)
    assert check.main([]) == 0
    assert len(calls) == 4
    assert all(command[:2] == [sys.executable, "-m"] for command, _ in calls)
    assert calls[-1][0][2:5] == ["pytest", "tests", "-m"]
    assert "not perf" in calls[-1][0]
    assert not any("--ignore" in part for command, _ in calls for part in command)
    assert all(kwargs["cwd"] == check.ROOT for _, kwargs in calls)
    assert calls[0][0][2:] == ["ruff", "check", "src", "tests", "scripts", "tools", "firmware"]
    assert calls[1][0][2:] == [
        "ruff",
        "format",
        "--check",
        "src",
        "tests",
        "scripts",
        "tools",
        "firmware",
    ]


def test_failure_stops_following_checks_and_propagates_exit_code(monkeypatch):
    check = _load_check()
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 7)

    monkeypatch.setattr(check.subprocess, "run", run)
    assert check.main([]) == 7
    assert len(calls) == 1


def test_selecting_tests_keeps_full_test_scope(monkeypatch):
    check = _load_check()
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(check.subprocess, "run", run)
    assert check.main(["--only", "tests"]) == 0
    assert len(calls) == 1
    assert calls[0][2:4] == ["pytest", "tests"]
