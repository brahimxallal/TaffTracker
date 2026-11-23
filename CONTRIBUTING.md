# Contributing

Thanks for your interest in TaffTracker. This project targets
low-latency real-time operation, so changes must preserve or improve the
measured performance envelope for the same input, host and engine. Report
clock domains and processing percentiles; do not infer physical servo latency.

## Setup

1. Set up Python 3.12 and the software profile using the
   [installation guide](docs/INSTALL.md#2-clone-and-set-up-python).
2. Put GCC or Clang on PATH for the firmware host tests.
3. Run `python scripts/check.py` with the software environment active.
4. To enable commit hooks, run `pre-commit install` from that environment.

Use the [GPU profile](docs/INSTALL.md#4-export-tensorrt-engines-on-the-playback-host)
for TensorRT work. Keep a working GPU environment until its replacement
passes playback on the target rig.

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

Ruff is the Python formatter and linter. `scripts/check.py` enforces the
explicit mypy boundary list in `pyproject.toml`; legacy modules are not claimed
fully typed. Expand that list as boundaries are repaired.

See `AGENTS.md` for the full list.

## Maintaining dependencies

Edit `pyproject.toml`, then use the pinned `uv` version from the
[installation guide](docs/INSTALL.md#2-clone-and-set-up-python) to update
the lock and regenerate the pip exports. If `uv` on PATH is missing or
differs from the pin, use the tooling environment's executable.

```bash
uv lock
uv export --locked --no-dev --no-hashes --no-emit-project -o requirements.txt
uv export --locked --no-dev --extra dev --extra gui --no-hashes --no-emit-project -o requirements-dev.txt
uv export --locked --no-dev --extra gpu --extra gui --no-hashes --no-emit-project --emit-index-url -o requirements-gpu.txt
uv lock --check
```

Sync the changed profile and rerun its checks. GPU dependency changes need
engine export and playback on the target GPU before they are validated for use.

## Reporting a security issue

See [SECURITY.md](SECURITY.md). Please do not open public issues for vulnerabilities.
