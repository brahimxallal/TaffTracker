"""One-command setup: Python environment, GPU packages, pose weights, TensorRT engine, check.

Run it through ``setup.bat``/``setup.ps1`` on Windows or ``./setup.sh`` on Linux, or
directly with a 64-bit Python 3.12: ``python -m scripts.setup``. Every step is skipped
when it is already done, so the command is safe to run again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# TensorRT 10 for CUDA 13 (the locked GPU stack) supports compute capability 7.5
# (Turing) and newer and needs an R580 or newer NVIDIA driver.
MIN_COMPUTE = (7, 5)
MIN_DRIVER = 580
GPU_FREE_GB = 12.0
SOFTWARE_FREE_GB = 3.0
TESTED_VRAM_MIB = 4096  # GTX 1650 SUPER, the GPU named in docs/INSTALL.md

HUMAN_WEIGHTS = Path("models/yolo26n-person-17pose.pt")
PUBLIC_WEIGHTS = "yolo26n-pose.pt"  # Ultralytics YOLO26n pose, COCO, 17 keypoints
DOG_WEIGHTS = Path("models/Enhanceddog/best.pt")
STAMP_NAME = "taff-setup.json"
TOOLS_DIR = Path(".codex_tools")
# The scrcpy bundle config.yaml points at (scrcpy.scrcpy_dir). The SHA-256 is the
# one scrcpy publishes in doc/windows.md for this release.
SCRCPY_NAME = "scrcpy-win64-v5.0.1"
SCRCPY_URL = f"https://github.com/Genymobile/scrcpy/releases/download/v5.0.1/{SCRCPY_NAME}.zip"
SCRCPY_SHA256 = "b12a2c4ee8be317422451fc7dcf8ee20a71b5ea7ef9ad73ddd825a25316227a5"
SCRCPY_MAX_BYTES = 64 * 1024 * 1024
PLATFORMIO_SPEC = "platformio==6.2.0"  # the version CI builds the firmware with
PLATFORMIO_VENV = TOOLS_DIR / "platformio"

QUERY = "name,driver_version,compute_cap,memory.total"
QUERY_FALLBACK = "name,driver_version,memory.total"

Runner = Callable[..., subprocess.CompletedProcess[str]]


class SetupError(Exception):
    """A failed step. The message says what failed and what to do next."""


@dataclass(frozen=True)
class Gpu:
    index: int
    name: str
    driver: str
    compute: tuple[int, int] | None
    memory_mib: int | None

    @property
    def driver_major(self) -> int | None:
        head = self.driver.split(".", 1)[0]
        return int(head) if head.isdigit() else None

    @property
    def compute_text(self) -> str:
        return f"{self.compute[0]}.{self.compute[1]}" if self.compute else "unknown"


@dataclass(frozen=True)
class GpuProbe:
    status: str  # "none", "ok" or "error"
    gpus: tuple[Gpu, ...] = ()
    detail: str = ""


@dataclass
class Plan:
    profile: str  # "gpu" or "software"
    venv: Path
    requirements: Path
    gpu: Gpu | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def uses_gpu(self) -> bool:
        return self.profile == "gpu"


def _int_or_none(text: str) -> int | None:
    digits = "".join(ch for ch in text if ch.isdigit())
    return int(digits) if digits else None


def _compute_or_none(text: str) -> tuple[int, int] | None:
    major, dot, minor = text.strip().partition(".")
    if dot and major.isdigit() and minor.isdigit():
        return int(major), int(minor)
    return None


def parse_nvidia_smi(text: str, *, with_compute: bool = True) -> list[Gpu]:
    """Parse ``nvidia-smi --query-gpu=... --format=csv,noheader`` output."""
    gpus: list[Gpu] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        expected = 4 if with_compute else 3
        # GPU names have no fixed shape, so split the fixed fields off the right.
        parts = [part.strip() for part in line.rsplit(",", expected - 1)]
        if len(parts) < expected or not parts[0]:
            continue
        name, driver = parts[0], parts[1]
        if with_compute:
            compute, memory = _compute_or_none(parts[2]), _int_or_none(parts[3])
        else:
            compute, memory = None, _int_or_none(parts[2])
        gpus.append(Gpu(len(gpus), name, driver, compute, memory))
    return gpus


def detect_gpus(run: Runner = subprocess.run) -> GpuProbe:
    """Ask nvidia-smi for the NVIDIA GPUs. No nvidia-smi means no usable NVIDIA GPU."""
    smi = shutil.which("nvidia-smi")
    if smi is None and os.name == "nt":
        legacy = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        legacy = legacy / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe"
        smi = str(legacy) if legacy.is_file() else None
    if smi is None:
        return GpuProbe("none")
    last_error = ""
    for query, with_compute in ((QUERY, True), (QUERY_FALLBACK, False)):
        try:
            result = run(
                [smi, f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return GpuProbe("error", detail=str(exc))
        if result.returncode == 0:
            gpus = parse_nvidia_smi(result.stdout, with_compute=with_compute)
            return GpuProbe("ok", tuple(gpus)) if gpus else GpuProbe("none")
        lines = (result.stdout + result.stderr).strip().splitlines()
        last_error = lines[0].strip() if lines else f"exit code {result.returncode}"
    return GpuProbe("error", detail=last_error)


def _visible_index(visible_devices: str | None) -> int:
    """CUDA numbers GPUs from CUDA_VISIBLE_DEVICES; the tracker always uses CUDA device 0."""
    if visible_devices:
        first = visible_devices.split(",", 1)[0].strip()
        if first.isdigit():
            return int(first)
    return 0


def _supported(gpu: Gpu) -> bool:
    return gpu.compute is not None and gpu.compute >= MIN_COMPUTE


def choose_plan(
    probe: GpuProbe, *, cpu: bool, root: Path = ROOT, visible_devices: str | None = None
) -> Plan:
    """Pick the GPU or software profile from what nvidia-smi reported."""
    software = Plan("software", root / ".venv-software", root / "requirements-dev.txt")
    gpu_note = "Live tracking needs an NVIDIA GPU with compute 7.5 or newer."
    if cpu:
        software.notes.append(
            "Skipping the GPU stack (--cpu). The tests will work; live tracking will not."
        )
        return software
    if probe.status == "none":
        software.notes.append(f"No NVIDIA GPU found. Setting up the tests only. {gpu_note}")
        return software
    if probe.status == "error":
        raise SetupError(
            f"nvidia-smi failed ({probe.detail.rstrip('.')}). Install or repair the NVIDIA driver, "
            "or run setup with --cpu for the tests only."
        )
    index = _visible_index(visible_devices)
    by_index = {gpu.index: gpu for gpu in probe.gpus}
    if index not in by_index:
        raise SetupError(
            f"CUDA_VISIBLE_DEVICES points at GPU {index}, but nvidia-smi lists "
            f"{len(probe.gpus)} GPU(s). Fix CUDA_VISIBLE_DEVICES or unset it."
        )
    gpu = by_index[index]
    major = gpu.driver_major
    if major is None or major < MIN_DRIVER:
        raise SetupError(
            f"{gpu.name} uses NVIDIA driver {gpu.driver}; the CUDA 13 packages need driver "
            f"{MIN_DRIVER} or newer. Update the driver, or run setup with --cpu for the tests only."
        )
    if gpu.compute is None:
        raise SetupError(
            f"Could not read the compute capability of {gpu.name}. Update the NVIDIA driver, "
            "or run setup with --cpu for the tests only."
        )
    if not _supported(gpu):
        software.gpu = gpu
        software.notes.append(
            f"{gpu.name} has compute {gpu.compute_text}. TensorRT with CUDA 13 needs 7.5 "
            "or newer, so setup installs the tests only."
        )
        others = [other for other in probe.gpus if other.index != index and _supported(other)]
        if others:
            software.notes.append(
                f"GPU {others[0].index} ({others[0].name}) is supported. Set "
                f"CUDA_VISIBLE_DEVICES={others[0].index} and run setup again to use it."
            )
        return software
    plan = Plan("gpu", root / ".venv", root / "requirements-gpu.txt", gpu=gpu)
    if gpu.memory_mib is not None and gpu.memory_mib < TESTED_VRAM_MIB:
        plan.notes.append(
            f"{gpu.name} has {gpu.memory_mib} MiB of memory, less than the 4 GB card this "
            "project was tested on. Export and tracking may still work; check them."
        )
    return plan


def check_host(
    version: tuple[int, int] = (sys.version_info[0], sys.version_info[1]),
    pointer_bits: int = struct.calcsize("P") * 8,
    system: str = sys.platform,
    machine: str = platform.machine(),
) -> None:
    if version != (3, 12) or pointer_bits != 64:
        hint = (
            "winget install -e --id Python.Python.3.12"
            if system == "win32"
            else "your package manager (for example: sudo apt install python3.12 python3.12-venv)"
        )
        raise SetupError(
            f"This is Python {version[0]}.{version[1]} ({pointer_bits}-bit); TaffTracker needs "
            f"64-bit Python 3.12. Install it with {hint}, then run setup again."
        )
    supported = (system == "win32" and machine.upper() == "AMD64") or (
        system.startswith("linux") and machine == "x86_64"
    )
    if not supported:
        raise SetupError(
            f"The locked packages cover Windows x64 and Linux x86_64 only, not {system} "
            f"{machine}. Use one of those systems."
        )


def venv_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def requirements_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stamp(requirements: Path) -> dict[str, str]:
    return {
        "requirements": requirements.name,
        "sha256": requirements_digest(requirements),
        "root": str(requirements.parent.resolve()),
    }


def stamp_matches(venv: Path, requirements: Path) -> bool:
    """True when setup already installed this exact requirements file into ``venv``."""
    try:
        stamp = json.loads((venv / STAMP_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(stamp, dict) and stamp == _stamp(requirements)


def write_stamp(venv: Path, requirements: Path) -> None:
    text = json.dumps(_stamp(requirements), indent=2) + "\n"
    (venv / STAMP_NAME).write_text(text, encoding="utf-8")


def pending_installs(report: dict[str, object]) -> list[str]:
    """Names pip would install or change, from ``pip install --dry-run --report``."""
    items = report.get("install")
    names: list[str] = []
    if isinstance(items, list):
        for item in items:
            metadata = item.get("metadata") if isinstance(item, dict) else None
            if isinstance(metadata, dict):
                names.append(f"{metadata.get('name')}=={metadata.get('version')}")
    return names


def _download(url: str, destination: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "TaffTracker-setup"})
    with urllib.request.urlopen(request, timeout=60) as response, destination.open("wb") as out:
        total = 0
        while chunk := response.read(1 << 16):
            total += len(chunk)
            if total > SCRCPY_MAX_BYTES:
                raise ValueError("the download is larger than expected")
            out.write(chunk)


def install_scrcpy_archive(archive: Path, tools_dir: Path) -> Path:
    """Check the archive against the pinned SHA-256 and unpack only the expected folder."""
    digest = hashlib.sha256()
    with archive.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    if digest.hexdigest() != SCRCPY_SHA256:
        raise ValueError("the scrcpy download did not match the published SHA-256")
    prefix = SCRCPY_NAME + "/"
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        for name in names:
            parts = Path(name).parts
            if not name.startswith(prefix) or ".." in parts or Path(name).is_absolute():
                raise ValueError(f"unexpected path in the scrcpy archive: {name}")
        bundle.extractall(tools_dir)
    return tools_dir / SCRCPY_NAME


class Setup:
    def __init__(
        self,
        plan: Plan,
        *,
        root: Path = ROOT,
        yes: bool = False,
        dry_run: bool = False,
        run: Runner = subprocess.run,
        ask: Callable[[str], str] = input,
        interactive: bool | None = None,
        fetch: Callable[[str, Path], object] | None = None,
    ) -> None:
        self.plan = plan
        self._fetch = fetch or _download
        self.root = root
        self.yes = yes
        self.dry_run = dry_run
        self._run = run
        self._ask = ask
        self.interactive = sys.stdin.isatty() if interactive is None else interactive
        self.python = venv_python(plan.venv)
        self.step_number = 0

    # -- helpers -------------------------------------------------------------
    def step(self, title: str) -> None:
        self.step_number += 1
        print(f"\n[{self.step_number}] {title}", flush=True)

    def confirm(self, question: str, *, default: bool) -> bool:
        if self.yes:
            return True
        if not self.interactive:
            return default
        suffix = " [Y/n] " if default else " [y/N] "
        answer = self._ask(question + suffix).strip().lower()
        return default if not answer else answer in ("y", "yes")

    def call(
        self,
        command: Sequence[str | Path],
        *,
        capture: bool = False,
        env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        args = [str(part) for part in command]
        if not capture:
            print("  > " + subprocess.list2cmdline(args), flush=True)
        try:
            return self._run(
                args,
                cwd=self.root,
                env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", **(env or {})},
                capture_output=capture,
                text=True,
                check=False,
            )
        except OSError as exc:
            raise SetupError(
                f"Could not start {Path(args[0]).name}: {exc}. Run setup again."
            ) from exc

    def pip_install(self) -> list[str | Path]:
        return [self.python, "-m", "pip", "install", "--disable-pip-version-check"]

    def venv_code(self, code: str, *args: str) -> subprocess.CompletedProcess[str]:
        return self.call([self.python, "-c", code, *args], capture=True)

    # -- steps ---------------------------------------------------------------
    def check_disk(self) -> None:
        need = GPU_FREE_GB if self.plan.uses_gpu else SOFTWARE_FREE_GB
        if self.plan.venv.exists():
            return
        free = shutil.disk_usage(self.root).free / 1e9
        if free < need:
            raise SetupError(
                f"Only {free:.1f} GB is free on the drive with the checkout; setup needs about "
                f"{need:.0f} GB for this profile. Free some space and run setup again."
            )

    def ensure_venv(self) -> None:
        name = self.plan.venv.name
        self.step(f"Python environment ({name})")
        if self.python.exists():
            result = self.venv_code(
                "import struct,sys;print(sys.version_info[:2]==(3,12) and struct.calcsize('P')==8)"
            )
            if result.returncode == 0 and result.stdout.strip() == "True":
                print(f"  Reusing {name}.")
                return
            raise SetupError(
                f"{name} exists but is not a working 64-bit Python 3.12 environment. "
                f"Rename or delete {name}, then run setup again."
            )
        if self.plan.venv.exists():
            raise SetupError(
                f"{name} exists but has no Python in it. Rename or delete {name}, "
                "then run setup again."
            )
        if self.dry_run:
            print(f"  Would create {name} with {sys.executable}.")
            return
        self.check_disk()
        result = self.call([sys.executable, "-m", "venv", self.plan.venv])
        if result.returncode != 0 or not self.python.exists():
            shutil.rmtree(self.plan.venv, ignore_errors=True)
            hint = (
                " On Debian or Ubuntu run: sudo apt install python3.12-venv"
                if sys.platform.startswith("linux")
                else ""
            )
            raise SetupError(f"Python could not create {name}.{hint} Then run setup again.")

    def install_packages(self) -> None:
        requirements = self.plan.requirements
        self.step(f"Packages from {requirements.name}")
        if not requirements.is_file():
            raise SetupError(
                f"{requirements.name} is missing from the checkout. Restore it with git, "
                "then run setup again."
            )
        if self.dry_run:
            state = (
                "already installed"
                if self.python.exists() and stamp_matches(self.plan.venv, requirements)
                else "would install"
            )
            print(f"  {requirements.name}: {state}.")
            if self.plan.uses_gpu:
                print("  The GPU packages (PyTorch, TensorRT, CUDA libraries) are several GB.")
            if not (self.python.exists() and self.project_installed()):
                print("  Would install the checkout itself with pip install --no-deps -e .")
            return
        if stamp_matches(self.plan.venv, requirements) and self.project_installed():
            print("  Already installed.")
            return
        install = True
        if self.preexisting_packages():
            # Never change a working environment silently: ask pip what would change.
            pending = self.pending(requirements)
            if pending == []:
                print("  Locked packages already present.")
                install = False
            elif not self.confirm(
                f"  {len(pending) if pending else 'Some'} package(s) in {self.plan.venv.name} "
                f"may differ from {requirements.name}. Install the locked versions?",
                default=False,
            ):
                raise SetupError(
                    f"{self.plan.venv.name} does not match {requirements.name} and was left "
                    "unchanged. Run setup again with --yes to install the locked versions."
                )
        if install:
            if self.plan.uses_gpu:
                print("  Downloading the GPU packages (several GB). This can take a while.")
            result = self.call([*self.pip_install(), "-r", requirements])
            if result.returncode != 0:
                raise SetupError(
                    f"pip could not install {requirements.name}. Check the internet connection "
                    "and free disk space, then run setup again."
                )
        if not self.project_installed():
            result = self.call([*self.pip_install(), "--no-deps", "-e", self.root])
            if result.returncode != 0:
                raise SetupError(
                    "pip could not install the checkout itself. Check the internet connection "
                    "(pip fetches setuptools), then run setup again."
                )
        write_stamp(self.plan.venv, requirements)

    def preexisting_packages(self) -> bool:
        """True when the environment already holds more than pip itself."""
        result = self.venv_code(
            "import importlib.metadata as m;"
            "print(len([d for d in m.distributions() if d.metadata['Name'] not in ('pip','setuptools')]))"
        )
        return result.returncode == 0 and result.stdout.strip() not in ("", "0")

    def pending(self, requirements: Path) -> list[str] | None:
        """What pip would change; None when pip cannot tell (for example, offline)."""
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "report.json"
            result = self.call(
                [
                    self.python,
                    "-m",
                    "pip",
                    "install",
                    "--disable-pip-version-check",
                    "--dry-run",
                    "--quiet",
                    "--report",
                    report_path,
                    "-r",
                    requirements,
                ],
                capture=True,
            )
            if result.returncode != 0 or not report_path.is_file():
                return None
            try:
                report = json.loads(report_path.read_text(encoding="utf-8"))
            except ValueError:
                return None
        return pending_installs(report) if isinstance(report, dict) else None

    def project_installed(self) -> bool:
        result = self.venv_code(
            # The checkout's own egg-info shadows the installed record, so look for the
            # distribution that pip recorded with a direct_url.json.
            "import importlib.metadata as m,sys\n"
            "urls=[d.read_text('direct_url.json') for d in m.distributions(name='vision_gimbal_tracker')]\n"
            "urls=[u for u in urls if u]\n"
            "sys.exit(1) if not urls else print(urls[0])",
        )
        if result.returncode != 0:
            return False
        try:
            info = json.loads(result.stdout or "{}")
        except ValueError:
            return False
        if not isinstance(info, dict) or not isinstance(info.get("dir_info"), dict):
            return False
        url = str(info.get("url", "")).rstrip("/")
        expected = self.root.resolve().as_uri().rstrip("/")
        if os.name == "nt":
            url, expected = url.lower(), expected.lower()
        return bool(info["dir_info"].get("editable")) and url == expected

    def check_cuda(self) -> None:
        self.step("CUDA and TensorRT in the environment")
        if self.dry_run:
            print("  Would check that PyTorch sees the GPU and TensorRT imports.")
            return
        result = self.venv_code(
            "import torch,tensorrt\n"
            "assert torch.cuda.is_available(), 'torch.cuda.is_available() is False'\n"
            "print(torch.cuda.get_device_name(0),'| CUDA',torch.version.cuda,'| TensorRT',tensorrt.__version__)\n",
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip().splitlines()
            raise SetupError(
                f"PyTorch or TensorRT cannot use the GPU ({detail[-1] if detail else 'no output'}). "
                f"Update the NVIDIA driver to {MIN_DRIVER} or newer, then run setup again."
            )
        print("  " + result.stdout.strip())

    def ensure_weights(self) -> list[str]:
        """Return the targets that have weights and can be exported."""
        self.step("Pose weights")
        targets: list[str] = []
        human = self.root / HUMAN_WEIGHTS
        if human.is_file():
            print(f"  Found {HUMAN_WEIGHTS.as_posix()}.")
            targets.append("human")
        elif self.dry_run:
            print(
                f"  Would download the public Ultralytics {PUBLIC_WEIGHTS} (COCO, 17 keypoints) "
                f"to {HUMAN_WEIGHTS.as_posix()}."
            )
            targets.append("human")
        else:
            download = human.parent / PUBLIC_WEIGHTS
            human.parent.mkdir(parents=True, exist_ok=True)
            result = self.call(
                [
                    self.python,
                    "-c",
                    "import sys\nfrom ultralytics.utils.downloads import attempt_download_asset\n"
                    "print(attempt_download_asset(sys.argv[1]))",
                    download,
                ],
                env={"YOLO_OFFLINE": "false", "YOLO_AUTOINSTALL": "false"},
            )
            if result.returncode != 0 or not download.is_file():
                raise SetupError(
                    "Could not download the public pose weights. Check the internet connection, "
                    f"or put your own 17-keypoint pose weights at {HUMAN_WEIGHTS.as_posix()}, "
                    "then run setup again."
                )
            download.replace(human)
            print(
                f"  Saved the public Ultralytics YOLO26n pose weights (AGPL-3.0) as "
                f"{HUMAN_WEIGHTS.as_posix()}."
            )
            targets.append("human")
        if (self.root / DOG_WEIGHTS).is_file():
            print(f"  Found {DOG_WEIGHTS.as_posix()}.")
            targets.append("dog")
        else:
            self.plan.notes.append(
                f"Dog tracking needs the custom 24-keypoint weights at {DOG_WEIGHTS.as_posix()} "
                "(not public). Put them there and run setup again to export the dog engine."
            )
        return targets

    def export_engines(self, targets: Sequence[str]) -> None:
        self.step("TensorRT engines")
        print(
            "  Settings: precision and image size from config.yaml models (fp16 and 640 as "
            "shipped), CUDA device 0, the exporter's 4 GB builder workspace limit."
        )
        if self.dry_run:
            for target in targets:
                print(f"  Would export the {target} engine unless a valid one exists.")
            return
        for target in targets:
            check = self.venv_code(
                "import sys\nfrom scripts.launcher import Launcher\n"
                "from src.inference.engine_validation import validate_tensorrt_engine_compatibility\n"
                "from src.shared.pose_schema import get_pose_schema\n"
                "app=Launcher(); cfg=app.load_config(); path=app.engine_path(cfg, sys.argv[1])\n"
                "print(path)\n"
                "validate_tensorrt_engine_compatibility(path, expected_num_keypoints="
                "get_pose_schema(sys.argv[1], cfg.paths.resolved_dog_pose_schema_path()).keypoint_count)\n",
                target,
            )
            if check.returncode == 0:
                print(f"  The {target} engine is valid for this GPU: {check.stdout.strip()}")
                continue
            print(f"  Exporting the {target} engine. This takes a few minutes the first time.")
            result = self.call([self.python, "-m", "scripts.launcher", "export", target])
            if result.returncode != 0:
                raise SetupError(
                    f"TensorRT export failed for the {target} model. Read the error above, "
                    "fix it, then run setup again."
                )

    def ensure_scrcpy(self) -> None:
        """Windows: download and unpack the pinned scrcpy bundle for phone cameras."""
        target = self.root / TOOLS_DIR / SCRCPY_NAME
        if (target / "scrcpy-server").is_file() and (target / "adb.exe").is_file():
            return
        self.step("Phone camera tool (scrcpy 5.0.1)")
        if self.dry_run:
            print(
                f"  Would download {SCRCPY_NAME}.zip, check its SHA-256 and unpack it to {target}."
            )
            return
        if not self.confirm(
            "Download scrcpy (about 11 MB) so an Android phone can be the camera?", default=True
        ):
            self.plan.notes.append("Phone cameras need scrcpy; run setup again to download it.")
            return
        archive = self.root / TOOLS_DIR / f"{SCRCPY_NAME}.zip.part"
        archive.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._fetch(SCRCPY_URL, archive)
            install_scrcpy_archive(archive, self.root / TOOLS_DIR)
        except (OSError, ValueError, zipfile.BadZipFile) as exc:
            self.plan.notes.append(
                f"Could not set up scrcpy ({exc}). USB webcams still work; run setup again "
                "for phone cameras."
            )
            return
        finally:
            archive.unlink(missing_ok=True)
        print(f"  Unpacked scrcpy to {target}.")

    def ensure_platformio(self) -> None:
        """Make PlatformIO available for launch.bat firmware upload."""
        from scripts.launcher import LauncherError, find_platformio

        try:
            find_platformio(self.root)
            return
        except LauncherError:
            pass
        self.step(f"Firmware toolchain ({PLATFORMIO_SPEC})")
        venv = self.root / PLATFORMIO_VENV
        if self.dry_run:
            print(f"  Would install {PLATFORMIO_SPEC} into {venv}.")
            return
        if not self.confirm(
            "Install PlatformIO so the launcher can flash the ESP32-S3?", default=True
        ):
            self.plan.notes.append(
                "Flashing the ESP32-S3 needs PlatformIO; run setup again to add it."
            )
            return
        python = venv_python(venv)
        if not python.exists():
            result = self.call([sys.executable, "-m", "venv", venv])
            if result.returncode != 0 or not python.exists():
                self.plan.notes.append(
                    "Could not create the PlatformIO environment; run setup again."
                )
                return
        result = self.call(
            [python, "-m", "pip", "install", "--disable-pip-version-check", PLATFORMIO_SPEC]
        )
        if result.returncode != 0:
            self.plan.notes.append(
                "PlatformIO did not install. Check the connection and run setup again."
            )
            return
        print(f"  PlatformIO is ready in {venv}.")

    def readiness_check(self) -> None:
        self.step("Readiness check (scripts.launcher check, as launch.bat check)")
        if self.dry_run:
            print(f"  Would run {self.python} -m scripts.launcher check.")
            return
        result = self.call([self.python, "-m", "scripts.launcher", "check"])
        if result.returncode != 0:
            raise SetupError(
                "The readiness check failed. Read the message above, fix it, then run setup again."
            )

    def run(self) -> int:
        plan = self.plan
        print("TaffTracker setup" + (" (dry run, nothing will change)" if self.dry_run else ""))
        if plan.gpu is not None:
            print(
                f"GPU: {plan.gpu.name}, compute {plan.gpu.compute_text}, driver {plan.gpu.driver}, "
                f"{plan.gpu.memory_mib or '?'} MiB"
            )
        print(
            f"Profile: {'GPU tracking' if plan.uses_gpu else 'software (tests only)'}, "
            f"environment {plan.venv.name}, packages {plan.requirements.name}"
        )
        for note in plan.notes:
            print("Note: " + note)
        if plan.uses_gpu and not self.dry_run and not self.python.exists():
            if not self.confirm("Download and install the GPU packages now?", default=True):
                print("Stopped before installing anything.")
                return 1
        first_new_note = len(plan.notes)
        self.ensure_venv()
        self.install_packages()
        if plan.uses_gpu:
            self.check_cuda()
            targets = self.ensure_weights()
            self.export_engines(targets)
        if plan.uses_gpu:
            if os.name == "nt":
                self.ensure_scrcpy()
            self.ensure_platformio()
        if self.dry_run and not self.python.exists():
            self.step("Readiness check (scripts.launcher check, as launch.bat check)")
            print("  Would run the readiness check once the environment exists.")
        else:
            self.readiness_check()
        self.print_next_steps(plan.notes[first_new_note:])
        return 0

    def print_next_steps(self, notes: Sequence[str]) -> None:
        windows = os.name == "nt"
        python = self.plan.venv.name + ("\\Scripts\\python.exe" if windows else "/bin/python")
        print("\nSetup finished." if not self.dry_run else "\nDry run finished.")
        for note in notes:
            print("Note: " + note)
        print("Next steps:")
        if self.plan.uses_gpu:
            if windows:
                print("  Track a person without the gimbal:  .\\launch.bat human --no-comm")
                print(
                    "  Flash the ESP32-S3 (check the port first):  .\\launch.bat firmware upload --dry-run"
                )
                print("  Then flash it:  .\\launch.bat firmware upload")
            else:
                print(
                    f"  Track a person without the gimbal:  {python} -m src.main --mode camera "
                    "--target human --source 0 --no-comm"
                )
                print(
                    "  Flash the ESP32-S3:  pio run -d firmware/esp32s3_gimbal -t upload "
                    "--upload-port /dev/ttyACM0"
                )
            print("  INT8 is optional and needs calibration frames: see docs/INSTALL.md section 4.")
        else:
            print(f"  Run the tests:  {python} scripts/check.py")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cpu", action="store_true", help="skip the GPU stack; tests only")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and change nothing")
    parser.add_argument("--yes", "-y", action="store_true", help="answer yes to every prompt")
    args = parser.parse_args(argv)
    try:
        check_host()
        probe = GpuProbe("none") if args.cpu else detect_gpus()
        plan = choose_plan(
            probe, cpu=args.cpu, visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES")
        )
        return Setup(plan, yes=args.yes, dry_run=args.dry_run).run()
    except SetupError as exc:
        print(f"\nSetup failed: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nSetup stopped. Run it again to continue where it left off.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
