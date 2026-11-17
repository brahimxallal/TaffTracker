# Contributing

Thanks for your interest in the Vision Gimbal Tracker. This project targets
low-latency real-time operation, so changes must preserve or improve the
measured performance envelope for the same input, host and engine. Report
clock domains and processing percentiles; do not infer physical servo latency.

## Setup

1. Python 3.12 exactly (see `.python-version`).
2. Create an isolated environment, then `pip install -r requirements-dev.txt`.
3. `pip install --no-deps -e .` and `python scripts/check.py`.
4. `pre-commit install` to enable format/lint hooks on every commit.

Optional for GPU-dependent features (TensorRT inference, real-time run):
use the separate locked GPU profile described in `docs/INSTALL.md`.
Keep an existing working GPU environment until its replacement passes playback.
The software tests and `python -m src.gui.app --demo` need no CUDA.

## Running tests

```bash
pytest                   # full suite
pytest -m unit           # fast unit layer
pytest -m integration    # cross-process tests
pytest -m "not perf"     # Windows and Linux software CI
pytest --cov=src         # with coverage
python scripts/check.py # identical local/CI scopes and failure handling
python -m build         # wheel and source distribution
python scripts/build_firmware.py # compile ESP32-S3 without flashing or loading local Wi-Fi settings
```

Package CI installs the wheel in a fresh Python 3.12 environment and runs
`python -I /absolute/path/to/checkout/scripts/verify_package.py` from outside
the checkout. Use that environment's Python for the same local check; it runs
the real software demo and checks that its child processes close.

## Benchmarks and validation

Run the maintained `tools.benchmarks`, `tools.diagnostics`, and
`tools.validation` modules from the repository root. Keep operator commands
in `scripts/` and production imports under `src/`. Tools may depend on the
application; the installed application runs independently of tools and their
generated data. Put production regression tests in `tests/`.

Use the offline playback benchmark for pipeline comparisons. It creates a
fresh local directory under `runs/` each time. Keep inputs,
per-rig settings, and run outputs local. Compare runs using the same clip,
config, duration, and host, then submit a production change separately with
a regression check. See the [benchmark commands](docs/TUNING.md#offline-playback-and-benchmarks).

```bash
python scripts/check.py
```

## Commit convention

[Conventional Commits](https://www.conventionalcommits.org/): `<type>(<scope>): <subject>`

Types: `feat`, `fix`, `refactor`, `perf`, `test`, `docs`, `chore`, `ci`, `build`.

Examples:
- `fix(tracking): clamp Kalman velocity before prediction`
- `perf(inference): hoist protocol imports out of hot loop`
- `docs: add laser-boresight calibration walkthrough`

## Pull request checklist

- [ ] `pre-commit run --all-files` passes
- [ ] `pytest -m "not perf"` passes locally
- [ ] New logic has at least one test
- [ ] No secrets, weights (`*.pt`), engines (`*.engine`), or large binaries staged
- [ ] `git status` reviewed before `git add`
- [ ] Relevant section of `AGENTS.md` updated if architecture shifts

## Architecture guardrails

These invariants must not be broken without explicit discussion:

- Three-process pipeline boundary (Capture / Inference / Output).
- Explicit `FrameLease` ownership for borrowed ring frames; nonblocking producer
  drops leased-slot input. No extra full-frame copy on the inference path.
- Fire-and-forget output transport (no blocking acks on the control path).
- Frozen-dataclass config (`src/config.py`) as the single source of runtime tuning.
- Kalman units: `vx`, `vy` are in **pixels/second**, not pixels/frame.
- Source geometry travels with each frame; transformed images keep physical camera axes.
- One transport writer owns sequence numbers, sends, and closure. No PID file authorizes killing.

Ruff 0.15.13 is the sole formatter/linter. `scripts/check.py` enforces the
explicit mypy boundary list in `pyproject.toml`; legacy modules are not claimed
fully typed. Expand that list as boundaries are repaired. Dependencies belong
in `pyproject.toml`; regenerate `uv.lock` and exported requirements together.

See `AGENTS.md` for the full list.

## Reporting a security issue

See [SECURITY.md](SECURITY.md). Please do not open public issues for vulnerabilities.
