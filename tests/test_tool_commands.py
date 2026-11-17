"""Supported checkout tools launch without opening hardware or transports."""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("arguments", "expected_option"),
    [
        (["-m", "tools.benchmarks.benchmark_pipeline"], "--duration"),
        (["-m", "tools.benchmarks.make_numbered_clip"], "--output"),
        (["-m", "tools.benchmarks.benchmark_preprocess"], "--no-gpu"),
        (["-m", "tools.benchmarks.analyze_velocity_smoother"], "--alpha-grid"),
        (["-m", "tools.diagnostics.run_report"], "run_dir"),
        (["-m", "tools.validation.tracking_suite"], "--frames"),
        (["scripts/benchmark_preprocess.py"], "--no-gpu"),
        (["scripts/benchmark_pipeline.py"], "--duration"),
        (["scripts/analyze_velocity_smoother.py"], "--alpha-grid"),
    ],
)
def test_supported_tool_command_help(arguments, expected_option):
    result = subprocess.run(
        [sys.executable, *arguments, "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert expected_option in result.stdout


def test_shipped_package_does_not_import_checkout_tools():
    violations = []
    for path in (ROOT / "src").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            else:
                continue
            if any(module.split(".")[0] == "tools" for module in modules):
                violations.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert not violations, violations
