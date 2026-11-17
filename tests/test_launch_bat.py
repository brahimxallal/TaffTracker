from __future__ import annotations

import json
import os
import subprocess
import venv
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_launch_batch_keeps_crlf_line_endings_for_cmd():
    data = (ROOT / "launch.bat").read_bytes()
    assert data.count(b"\n") == data.count(b"\r\n")


pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows launcher")


def run_batch(checkout, *arguments, input_text="", env=None, timeout=15):
    cmd = Path(os.environ["SystemRoot"]) / "System32/cmd.exe"
    args = " ".join('"' + arg + '"' for arg in arguments)
    command = f'"{cmd}" /d /v:off /s /c ""{checkout / "launch.bat"}" {args}"'
    return subprocess.run(
        command,
        cwd=checkout.parent,
        env={**os.environ, **(env or {})},
        input=input_text,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


@pytest.fixture
def checkout(tmp_path):
    directory = tmp_path / "tracker 100% ! & (test)"
    directory.mkdir()
    (directory / "launch.bat").write_bytes((ROOT / "launch.bat").read_bytes())
    (directory / "scripts").mkdir()
    venv.EnvBuilder(with_pip=False).create(directory / ".venv")
    return directory


def test_bootstrap_preserves_arguments_and_child_exit_code(checkout):
    (checkout / "scripts/launcher.py").write_text(
        "import json,sys\nfrom pathlib import Path\n"
        "Path('observed.json').write_text(json.dumps({'argv':sys.argv[1:], 'python':sys.executable, 'cwd':str(Path.cwd())}))\n"
        "sys.exit(23)\n"
    )
    source = "https://example.invalid/feed?first=1&second=!two!"
    result = run_batch(
        checkout,
        "human",
        "--source",
        source,
        env={"TAFF_PYTHON": "", "VIRTUAL_ENV": str(checkout / "missing active env")},
    )
    assert result.returncode == 23, result.stdout + result.stderr
    observed = json.loads((checkout / "observed.json").read_text())
    assert observed["argv"] == ["human", "--source", source]
    assert Path(observed["python"]).parent == checkout / ".venv/Scripts"
    assert Path(observed["cwd"]) == checkout


@pytest.mark.parametrize("input_text", ["0\n", ""])
def test_menu_starts_without_cuda_or_project_dependencies_and_handles_eof(checkout, input_text):
    (checkout / "scripts/launcher.py").write_bytes((ROOT / "scripts/launcher.py").read_bytes())
    result = run_batch(checkout, input_text=input_text, env={"TAFF_PYTHON": ""})
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Main menu" in result.stdout
    assert "Firmware" in result.stdout
    assert "Software demo" in result.stdout
    assert "CUDA not available" not in result.stdout


def test_direct_help_does_not_require_config_or_cuda(checkout):
    (checkout / "scripts/launcher.py").write_bytes((ROOT / "scripts/launcher.py").read_bytes())
    result = run_batch(checkout, "--help", env={"TAFF_PYTHON": ""})
    assert result.returncode == 0, result.stdout + result.stderr
    assert "--serial-port" in result.stdout
    assert "--dry-run" in result.stdout


def test_explicit_broken_python_fails_without_hanging(checkout):
    result = run_batch(checkout, "check", env={"TAFF_PYTHON": str(checkout / "missing.exe")})
    assert result.returncode == 1, result.stdout + result.stderr
    assert "Python 3.12 64-bit" in result.stdout


def test_scrcpy_dry_run_and_help_are_forwarded_to_python(checkout):
    (checkout / "scripts/launcher.py").write_text(
        "import json,sys\nfrom pathlib import Path\n"
        "Path('observed.json').write_text(json.dumps(sys.argv[1:]))\n"
    )
    for option in ("--dry-run", "--help"):
        system32 = str(Path(os.environ["SystemRoot"]) / "System32")
        result = run_batch(checkout, "scrcpy", option, env={"TAFF_PYTHON": "", "PATH": system32})
        assert result.returncode == 0, result.stdout + result.stderr
        assert json.loads((checkout / "observed.json").read_text()) == ["scrcpy", option]


def test_bare_preview_uses_shared_python_configuration(checkout):
    (checkout / "scripts/launcher.py").write_text(
        "import json,sys\nfrom pathlib import Path\n"
        "Path('observed.json').write_text(json.dumps(sys.argv[1:]))\n"
    )
    result = run_batch(checkout, "scrcpy", env={"TAFF_PYTHON": ""})
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads((checkout / "observed.json").read_text()) == ["scrcpy"]
