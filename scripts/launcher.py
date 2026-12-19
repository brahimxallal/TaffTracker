"""Interactive checkout launcher. Menus and device discovery never require CUDA."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.config import PipelineConfig

ROOT = Path(__file__).resolve().parents[1]


ESPRESSIF_VID = 0x303A
# CP210x (Silicon Labs), CH34x (WCH) and FTDI bridges used on ESP32 dev boards.
USB_UART_VIDS = frozenset({0x10C4, 0x1A86, 0x0403})


class LauncherError(ValueError):
    """An actionable launcher error, displayed without an implementation traceback."""


@dataclass(frozen=True)
class LaunchOptions:
    mode: str = "camera"
    target: str = "human"
    source: str | None = None
    source_backend: str | None = None
    comm: str | None = None
    serial_port: str | None = None
    udp_host: str | None = None
    udp_port: int | None = None
    fov: float | None = None
    debug: bool = False
    headless: bool = False
    profile: bool = False
    no_quit: bool = False

    def __post_init__(self):
        choices = {
            "mode": ("camera", "video"),
            "target": ("human", "dog"),
            "comm": (None, "serial", "udp", "auto", "none"),
            "source_backend": (
                None,
                "opencv",
                "phone_yuv",
                "phone_mpeg",
                "phone_h264",
                "droidcam",
                "scrcpy",
            ),
        }
        for name, allowed in choices.items():
            if getattr(self, name) not in allowed:
                raise LauncherError(f"Invalid {name}: choose from {allowed}.")
        for name in ("source", "serial_port", "udp_host"):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, str)
                or not value.strip()
                or any(c in value for c in "\x00\r\n")
            ):
                raise LauncherError(f"{name} must be nonempty text on one line.")
        for name in ("debug", "headless", "profile", "no_quit"):
            if type(getattr(self, name)) is not bool:
                raise LauncherError(f"{name} must be true or false.")
        if self.fov is not None and (
            type(self.fov) not in (int, float)
            or not math.isfinite(self.fov)
            or not 0 < self.fov < 180
        ):
            raise LauncherError("Camera FOV must be between 0 and 180 degrees.")
        if self.udp_port is not None and (
            type(self.udp_port) is not int or not 1 <= self.udp_port <= 65535
        ):
            raise LauncherError("UDP port must be an integer between 1 and 65535.")

    def overrides(self) -> dict:
        values = {key: value for key, value in asdict(self).items() if value is not None}
        if self.comm == "none" or self.mode == "video":
            values.pop("comm", None)
            values["no_comm"] = True
        if self.mode == "video":
            values.update(source_backend="opencv", backend="auto")
        return values


def load_options(path: Path) -> LaunchOptions:
    try:
        if path.stat().st_size > 16_384:
            raise LauncherError("Saved launch settings are too large; start a new setup.")
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or set(data) - {f.name for f in fields(LaunchOptions)}:
            raise LauncherError(
                "Saved launch settings contain unsupported fields; start a new setup."
            )
        return LaunchOptions(**data)
    except (OSError, TypeError, json.JSONDecodeError) as exc:
        raise LauncherError("Could not read saved launch settings; start a new setup.") from exc


def save_options(path: Path, options: LaunchOptions) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(asdict(options), indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def discover_ports() -> list:
    try:
        from serial.tools.list_ports import comports
    except ImportError as exc:
        raise LauncherError(
            "Serial discovery needs pyserial. Install requirements.txt in the selected Python environment."
        ) from exc
    return sorted(comports(), key=lambda item: item.device)


def choose_serial_port(
    configured: str, ports: list, *, explicit: str | None = None, allow_missing: bool = False
) -> str | None:
    devices = {item.device.casefold(): item.device for item in ports}
    if explicit:
        if explicit.casefold() in devices:
            return devices[explicit.casefold()]
        raise LauncherError(
            f"Serial port {explicit} is not connected. Connect it or select a listed port."
        )
    if configured.casefold() in devices:
        return devices[configured.casefold()]
    native = [item.device for item in ports if getattr(item, "vid", None) == ESPRESSIF_VID]
    if len(native) == 1:
        return native[0]
    if len(native) > 1:
        raise LauncherError(
            "Multiple ESP32 devices found. Select one with --serial-port or Custom Track."
        )
    # Many ESP32-S3 boards reach the PC through a USB-to-UART bridge instead.
    bridges = [item.device for item in ports if getattr(item, "vid", None) in USB_UART_VIDS]
    if len(bridges) == 1:
        return bridges[0]
    if len(bridges) > 1:
        raise LauncherError(
            "Several USB serial adapters found. Select the ESP32 with --serial-port or Custom Track."
        )
    if allow_missing:
        return None
    raise LauncherError(
        f"Configured port {configured} is absent and no single ESP32 or USB serial adapter was found. Connect the gimbal or select its port explicitly."
    )


def find_platformio(root: Path = ROOT) -> str:
    candidates = (
        root / ".codex_tools/platformio/Scripts/pio.exe",  # installed by setup
        root / ".codex_tools/platformio/bin/pio",
        Path.home() / ".platformio/penv/Scripts/pio.exe",
    )
    local = next((path for path in candidates if path.is_file()), None)
    found = str(local) if local else shutil.which("pio")
    if not found:
        raise LauncherError(
            "PlatformIO was not found. Run setup again to install it, or add pio to PATH."
        )
    return found


def firmware_command(
    root: Path, action: str, executable: str, port: str | None = None
) -> tuple[list[str], Path, dict[str, str]]:
    label = {"build": "Build", "clean": "Clean", "upload": "Upload", "monitor": "Monitor"}[action]
    data = json.loads((root / ".vscode/tasks.json").read_text(encoding="utf-8"))
    task = next((item for item in data["tasks"] if item["label"] == f"Firmware: {label}"), None)
    if task is None or task.get("command") != "pio":
        raise LauncherError(f"Missing supported Firmware: {label} task in .vscode/tasks.json.")
    environment = next(item["default"] for item in data["inputs"] if item["id"] == "firmwareEnv")
    command = [
        executable,
        *(arg.replace("${input:firmwareEnv}", environment) for arg in task["args"]),
    ]
    if action in ("upload", "monitor"):
        if not port:
            raise LauncherError("Choose a connected serial port for this firmware action.")
        command += [f"--{action}-port", port]
    options = task["options"]
    cwd = Path(options["cwd"].replace("${workspaceFolder}", str(root)))
    return command, cwd, dict(options["env"])


def run_command(command: list[str], *, cwd: Path, env: dict[str, str] | None = None) -> int:
    """Run a child without shell evaluation; give Ctrl+C cleanup time before termination."""
    child_env = {
        **os.environ,
        **(env or {}),
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
        "YOLO_OFFLINE": "true",
        "YOLO_AUTOINSTALL": "false",
    }
    try:
        with subprocess.Popen(command, cwd=cwd, env=child_env, shell=False) as child:
            try:
                return child.wait()
            except KeyboardInterrupt:
                print(
                    "\nStopping; waiting for the running tool to release its resources...",
                    flush=True,
                )
                try:
                    child.wait(timeout=15)
                except (subprocess.TimeoutExpired, KeyboardInterrupt):
                    child.terminate()
                    try:
                        child.wait(timeout=5)
                    except (subprocess.TimeoutExpired, KeyboardInterrupt):
                        child.kill()
                        child.wait()
                return 130
    except OSError as exc:
        raise LauncherError(f"Could not start {Path(command[0]).name}: {exc}") from exc


class Launcher:
    def __init__(
        self,
        root: Path = ROOT,
        *,
        config_path: Path | None = None,
        serial_port: str | None = None,
        dry_run: bool = False,
    ):
        self.root = root.resolve()
        self.config_path = (config_path or self.root / "config.yaml").resolve()
        self.serial_port = serial_port
        self.dry_run = dry_run
        self.state_path = self.root / "logs/.last_launch.json"

    def load_config(self, overrides: dict | None = None) -> PipelineConfig:
        try:
            import yaml

            from src.config_loader import build_config_from_yaml
            from src.rig_profile import load_runtime_yaml
        except ImportError as exc:
            raise LauncherError(
                f"Configuration needs {exc.name}. Install requirements.txt in the selected Python environment."
            ) from exc
        try:
            if not self.config_path.is_file():
                raise LauncherError(
                    f"Config file not found: {self.config_path}. Use Edit Config to repair it."
                )
            return build_config_from_yaml(
                load_runtime_yaml(self.config_path), overrides, config_path=self.config_path
            )
        except yaml.YAMLError as exc:
            raise LauncherError(
                f"Invalid YAML in {self.config_path}. Use Edit Config to repair it."
            ) from exc

    def run(
        self, command: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None
    ) -> int:
        if self.dry_run:
            print("Command:", subprocess.list2cmdline(command))
            print("Working directory:", cwd or self.root)
            if env:
                print("Task environment:", json.dumps(env, sort_keys=True))
            return 0
        return run_command(command, cwd=cwd or self.root, env=env)

    def python(self, *arguments: str) -> list[str]:
        return [sys.executable, "-X", "utf8", *arguments]

    def engine_path(self, config: PipelineConfig, target: str) -> Path:
        path = (
            config.models.person_engine_path if target == "human" else config.models.dog_engine_path
        )
        return path if path.is_absolute() else self.root / path

    def tracking_command(self, options: LaunchOptions, *, ports: list | None = None) -> list[str]:
        values = options.overrides()
        config = self.load_config(values)
        if config.comms.enabled and config.comms.channel in ("serial", "auto"):
            selected = choose_serial_port(
                config.comms.serial_port,
                discover_ports() if ports is None else ports,
                explicit=options.serial_port or self.serial_port,
                allow_missing=config.comms.channel == "auto",
            )
            if selected:
                values["serial_port"] = selected
                print(f"ESP32 serial port: {selected}")
            elif config.comms.channel == "auto":
                print("No USB ESP32 found; Auto transport will use its configured UDP fallback.")
        command = self.python("-m", "src.main", "--config", str(self.config_path))
        for name, value in values.items():
            if value is False:
                continue
            command.append("--" + name.replace("_", "-"))
            if value is not True:
                command.append(str(value))
        return command

    def gpu_check(self) -> int:
        code = (
            "import sys\n"
            "try:\n import torch,tensorrt,cv2\n from cuda.bindings import runtime\n"
            "except ImportError as e:\n print('Missing GPU dependency:',e.name); print('Use a validated GPU environment; see requirements-gpu.txt.'); sys.exit(1)\n"
            "if not torch.cuda.is_available():\n print('CUDA is unavailable in this Python environment.'); sys.exit(1)\n"
            "print('GPU:',torch.cuda.get_device_name(0),'| TensorRT:',tensorrt.__version__)\n"
        )
        return self.run(self.python("-c", code))

    def ensure_engine(
        self, config: PipelineConfig, target: str, *, interactive: bool = False
    ) -> bool:
        from src.shared.pose_schema import get_pose_schema

        if self.gpu_check():
            return False
        path = self.engine_path(config, target)
        keypoints = get_pose_schema(
            target, config.paths.resolved_dog_pose_schema_path()
        ).keypoint_count
        code = (
            "import sys\nfrom pathlib import Path\n"
            "from src.inference.engine_validation import validate_tensorrt_engine_compatibility\n"
            "try:\n validate_tensorrt_engine_compatibility(Path(sys.argv[1]), expected_num_keypoints=int(sys.argv[2]))\n"
            "except Exception as e:\n print(e); sys.exit(1)\n"
            "print('Engine compatibility verified.')\n"
        )
        if path.is_file() and self.run(self.python("-c", code, str(path), str(keypoints))) == 0:
            return True
        print(f"Missing or incompatible engine: {path}")
        if not interactive or input("Export a replacement now? [y/N]: ").strip().lower() != "y":
            print(
                f"Use Export Engines or launch.bat export {target} in the selected GPU environment."
            )
            return False
        return (
            self.export(target) == 0
            and path.is_file()
            and self.run(self.python("-c", code, str(path), str(keypoints))) == 0
        )

    def track(
        self, options: LaunchOptions, *, interactive: bool = False, remember: bool = False
    ) -> int:
        command = self.tracking_command(options)
        if self.dry_run:
            return self.run(command)
        if not self.ensure_engine(
            self.load_config(options.overrides()), options.target, interactive=interactive
        ):
            return 1
        if interactive or sys.stdin.isatty():
            self.offer_calibration(options)
            command = self.tracking_command(options)
        if remember:
            try:
                save_options(self.state_path, options)
            except OSError as exc:
                print(f"Could not save custom settings: {exc}")
        print(
            "Starting tracker. ESC or Ctrl+C stops it; H shows controls. Auxiliaries start disarmed."
        )
        while True:
            result = self.run(command)
            print(
                "Tracker stopped by Ctrl+C."
                if result == 130
                else f"Tracker exited with code {result}."
            )
            if not interactive or input("R = relaunch, Enter = menu: ").strip().lower() != "r":
                return result
            command = self.tracking_command(options)

    def gui(self, *, demo: bool = False) -> int:
        command = self.python("-m", "src.gui.app", "--config", str(self.config_path))
        if demo:
            command.append("--demo")
        else:
            config = self.load_config()
            if config.comms.enabled and config.comms.channel in ("serial", "auto"):
                selected = choose_serial_port(
                    config.comms.serial_port,
                    discover_ports(),
                    explicit=self.serial_port,
                    allow_missing=True,
                )
                if selected:
                    command += ["--serial-port", selected]
        return self.run(command)

    def firmware(self, action: str) -> int:
        executable = find_platformio(self.root)
        port = None
        if action in ("upload", "monitor"):
            try:
                configured = self.load_config().comms.serial_port
            except (LauncherError, ValueError):
                configured = ""
            port = choose_serial_port(configured, discover_ports(), explicit=self.serial_port)
            print(f"Firmware {action}: {port}")
        # Rebuild is two existing task definitions, never an interpreted shell string.
        for step in ("clean", "build") if action == "rebuild" else (action,):
            command, cwd, env = firmware_command(self.root, step, executable, port)
            result = self.run(command, cwd=cwd, env=env)
            if result:
                return result
        return 0

    def export(self, target: str) -> int:
        config = self.load_config()
        if self.root / config.models.engine_dir != self.root / "engines":
            raise LauncherError(
                "The export tool writes to engines/. Your custom models.engine_dir must be populated separately or set to engines."
            )
        models = {
            "human": (config.models.person_model_path, Path("models/yolo26n-person-17pose.pt")),
            "dog": (config.models.dog_model_path, Path("models/Enhanceddog/best.pt")),
        }
        for selected in ("human", "dog") if target == "all" else (target,):
            configured, supported = models[selected]
            if (self.root / configured).resolve() != (self.root / supported).resolve():
                raise LauncherError(
                    f"The export tool does not use your custom {selected} model path. Export that model separately to the configured engine path."
                )
        command = self.python(
            "-m",
            "scripts.export_engines",
            "--workspace",
            str(self.root),
            "--target",
            target,
            "--imgsz",
            str(config.models.image_size),
            "--precision",
            config.models.precision,
        )
        if not self.dry_run and self.gpu_check():
            return 1
        return self.run(command)

    def calibrate(self, flag: str | None = None) -> int:
        """Run the calibration tool. No flag is the automatic rig calibration."""
        config = self.load_config()
        port = choose_serial_port(
            config.comms.serial_port, discover_ports(), explicit=self.serial_port
        )
        command = self.python(
            "-m",
            "scripts.calibrate",
            "--port",
            port,
            "--baud",
            str(config.comms.baud_rate),
            "--config",
            str(self.config_path),
        )
        if flag != "--reset":
            # The tool tries the configured camera first, then finds one that works.
            command += ["--backend", config.camera.backend]
        if flag and flag != "--auto":
            command.append(flag)
        return self.run(command)

    def needs_calibration(self) -> bool:
        from src.rig_profile import profile_path

        return not profile_path(self.config_path).is_file()

    def offer_calibration(self, options: LaunchOptions) -> None:
        """Before the first gimbal run on this rig, calibrate it (one question, for the laser)."""
        config = self.load_config(options.overrides())
        if not config.comms.enabled or config.comms.channel not in ("serial", "auto"):
            return
        if not self.needs_calibration():
            return
        try:
            port = choose_serial_port(
                config.comms.serial_port,
                discover_ports(),
                explicit=options.serial_port or self.serial_port,
                allow_missing=True,
            )
        except LauncherError:
            return
        if port is None:
            return
        print(
            "This gimbal has not been calibrated on this PC yet. Automatic calibration finds the "
            "servo directions, centres the laser and measures the camera FOV (about a minute). "
            "It turns the laser on."
        )
        answer = input("Calibrate now? [Y/n]: ").strip().lower()
        if answer not in ("", "y", "yes"):
            print(
                "Skipped. Run launch.bat calibrate any time; config.yaml values are used until then."
            )
            return
        if self.calibrate() != 0:
            print("Calibration did not finish; tracking uses the values in config.yaml.")

    def camera_preview(self, source: str | None = None) -> int:
        import cv2

        config = self.load_config()
        value = source or config.source
        backend = {
            "auto": cv2.CAP_ANY,
            "dshow": cv2.CAP_DSHOW,
            "msmf": cv2.CAP_MSMF,
            "ffmpeg": cv2.CAP_FFMPEG,
        }[config.camera.backend]
        capture = cv2.VideoCapture(int(value) if value.isdigit() else value, backend)
        try:
            if not capture.isOpened():
                raise LauncherError(
                    "Could not open the camera. Check the source and close other camera applications."
                )
            while True:
                ok, frame = capture.read()
                if not ok:
                    raise LauncherError("The camera stopped delivering frames.")
                cv2.imshow("Camera preview", frame)
                if (
                    cv2.waitKey(1) & 0xFF in (27, ord("q"))
                    or cv2.getWindowProperty("Camera preview", cv2.WND_PROP_VISIBLE) < 1
                ):
                    return 0
        finally:
            capture.release()
            cv2.destroyAllWindows()

    def check(self) -> int:
        print(
            f"Python: {sys.executable} ({sys.version.split()[0]}, {64 if sys.maxsize > 2**32 else 32}-bit)"
        )
        config = self.load_config()
        print(
            f"Config valid. Camera backend: {config.camera.source_backend}; transport: {config.comms.channel if config.comms.enabled else 'disabled'}"
        )
        for target in ("human", "dog"):
            path = self.engine_path(config, target)
            print(f"{target.title()} engine: {'present' if path.is_file() else 'missing'} ({path})")
        for name in ("cv2", "numpy", "scipy", "serial", "torch", "tensorrt", "PySide6"):
            found = importlib.util.find_spec(name) is not None
            print(f"{name}: {'installed' if found else 'not installed'}")
        for item in discover_ports():
            print(f"Serial: {item.device} ({item.description})")
        print(
            "Read-only check complete. CUDA, engine compatibility and camera capture are checked when starting tracking."
        )
        return 0

    def edit_config(self) -> int:
        if os.name != "nt":
            raise LauncherError(f"Open {self.config_path} in your editor.")
        return self.run(
            [str(Path(os.environ["SystemRoot"]) / "System32/notepad.exe"), str(self.config_path)]
        )

    def scrcpy(
        self, operation: str = "preview", *, fps: int | None = None, size: str | None = None
    ) -> int:
        command = self.python(
            "-m", "scripts.scrcpy_camera", operation, "--config", str(self.config_path)
        )
        if fps is not None:
            if fps < 60:
                raise LauncherError("Wireless camera requires at least 60 FPS.")
            command.extend(("--fps", str(fps)))
        if size is not None:
            command.extend(("--size", size))
        return self.run(command)

    def scrcpy_menu(self) -> int:
        choice = self.select(
            "Wireless camera (60 FPS minimum)",
            {
                "1": "Preview (automatic 60..120 FPS from config)",
                "2": "20-second FPS check (no recording)",
                "3": "List cameras, sizes, frame rates and encoders",
                "4": "Preview up to 240 FPS (supported phones)",
                "0": "Back",
            },
            default="1",
        )
        if choice == "0":
            return 0
        return self.scrcpy(
            {"1": "preview", "2": "benchmark", "3": "modes", "4": "preview"}[choice],
            fps=240 if choice == "4" else None,
        )

    @staticmethod
    def select(title: str, choices: dict[str, str], *, default: str | None = None) -> str:
        print("\n" + title)
        for key, label in choices.items():
            print(f"  {key} - {label}")
        while True:
            answer = (
                input(f"Select{f' [{default}]' if default else ''}: ").strip().lower() or default
            )
            if answer in choices:
                return answer
            print("Choose one of the listed options.")

    def calibration_menu(self) -> int:
        choice = self.select(
            "Gimbal calibration (USB)",
            {
                "1": "Automatic calibration (recommended)",
                "2": "Manual jog, then auto-refine",
                "3": "Reset offsets",
                "0": "Back",
            },
            default="1",
        )
        return (
            0
            if choice == "0"
            else self.calibrate({"1": None, "2": "--manual", "3": "--reset"}[choice])
        )

    def export_menu(self) -> int:
        choice = self.select(
            "Export TensorRT engines", {"1": "Human", "2": "Dog", "3": "All", "0": "Back"}
        )
        return 0 if choice == "0" else self.export({"1": "human", "2": "dog", "3": "all"}[choice])

    def firmware_menu(self) -> int:
        choice = self.select(
            "ESP32-S3 firmware",
            {
                "1": "Build",
                "2": "Build + upload",
                "3": "Serial monitor",
                "4": "Clean + rebuild",
                "0": "Back",
            },
        )
        return (
            0
            if choice == "0"
            else self.firmware(
                {"1": "build", "2": "upload", "3": "monitor", "4": "rebuild"}[choice]
            )
        )

    def diagnostics_menu(self) -> int:
        choice = self.select(
            "Diagnostics",
            {
                "1": "Laser debug (camera 0)",
                "2": "Laser capture (camera 0)",
                "3": "OpenCV camera preview",
                "4": "Software checks",
                "5": "Environment and connected ports",
                "0": "Back",
            },
        )
        if choice in ("1", "2"):
            (self.root / "logs").mkdir(exist_ok=True)
            return self.run(
                self.python("-m", f"scripts.{'laser_debug' if choice == '1' else 'laser_capture'}")
            )
        if choice == "3":
            config = self.load_config()
            source = (
                input(f"OpenCV camera index or URL [{config.source}]: ").strip() or config.source
            )
            return self.camera_preview(source)
        if choice == "4":
            return self.run(self.python("-m", "scripts.check"))
        return self.check() if choice == "5" else 0

    def custom_track(self) -> int:
        if (
            self.state_path.is_file()
            and input("L = reuse last custom settings, Enter = new setup: ").strip().lower() == "l"
        ):
            return self.track(load_options(self.state_path), interactive=True, remember=True)
        config = self.load_config()
        mode = (
            "camera"
            if self.select(
                "Mode", {"1": "Camera", "2": "Video playback (no hardware output)"}, default="1"
            )
            == "1"
            else "video"
        )
        target = (
            "human"
            if self.select("Target", {"1": "Human", "2": "Dog"}, default="1") == "1"
            else "dog"
        )
        if mode == "video":
            videos = sorted(
                path
                for path in (self.root / "videos").glob("*")
                if path.suffix.lower() in (".avi", ".mp4", ".mkv", ".mov")
            )
            for number, path in enumerate(videos, 1):
                print(f"  {number}: {path.name}")
            source = input("Video number, path or URL: ").strip()
            if source.isdigit() and 1 <= int(source) <= len(videos):
                source = str(videos[int(source) - 1])
            elif (self.root / "videos" / source).is_file():
                source = str(self.root / "videos" / source)
        else:
            source = input(f"Camera source [{config.source}]: ").strip() or config.source
        values = {"mode": mode, "target": target, "source": source}
        if mode == "camera":
            choice = self.select(
                "Gimbal output",
                {
                    "0": "Use config default",
                    "1": "Serial",
                    "2": "UDP",
                    "3": "Auto (serial -> UDP)",
                    "4": "None",
                },
                default="0",
            )
            values["comm"] = {"0": None, "1": "serial", "2": "udp", "3": "auto", "4": "none"}[
                choice
            ]
            if choice in ("1", "3"):
                ports = discover_ports()
                print("Connected ports:", ", ".join(item.device for item in ports) or "none")
                values["serial_port"] = input("Serial port [automatic selection]: ").strip() or None
            if choice == "2":
                values["udp_host"] = input(f"UDP host [{config.comms.udp_host}]: ").strip() or None
                raw_port = input(f"UDP port [{config.comms.udp_port}]: ").strip()
                values["udp_port"] = int(raw_port) if raw_port else None
            fov = input(f"Horizontal FOV [{config.camera.fov}]: ").strip()
            values["fov"] = float(fov) if fov else None
        print("Optional flags: debug headless profile no-quit (space separated)")
        flags = input("Flags [none]: ").strip().split()
        for value in flags:
            name = value.removeprefix("--").replace("-", "_")
            if name not in ("debug", "headless", "profile", "no_quit"):
                raise LauncherError(f"Unsupported custom flag: {value}")
            values[name] = True
        return self.track(LaunchOptions(**values), interactive=True, remember=True)

    def menu(self) -> int:
        choices = {
            "1": "Track Human",
            "2": "Track Dog",
            "3": "Custom Track",
            "4": "Calibrate",
            "5": "Export Engines",
            "6": "Diagnostics",
            "7": "Firmware",
            "8": "Edit Config",
            "9": "Wireless phone camera",
            "g": "Desktop GUI",
            "d": "Software demo (no hardware)",
            "c": "Check environment / ports",
            "0": "Exit",
        }
        while True:
            print(f"\nTAFF Tracker | Python: {sys.executable}")
            try:
                config = self.load_config()
                print(
                    f"Camera: {config.camera.source_backend} | Transport: {config.comms.channel if config.comms.enabled else 'disabled'} | Configured serial: {config.comms.serial_port}"
                )
            except (ValueError, OSError) as exc:
                print(f"Config needs attention: {exc}")
            choice = self.select("Main menu", choices)
            if choice == "0":
                return 0
            try:
                actions = {
                    "1": lambda: self.track(LaunchOptions(target="human"), interactive=True),
                    "2": lambda: self.track(LaunchOptions(target="dog"), interactive=True),
                    "3": self.custom_track,
                    "4": self.calibration_menu,
                    "5": self.export_menu,
                    "6": self.diagnostics_menu,
                    "7": self.firmware_menu,
                    "8": self.edit_config,
                    "9": self.scrcpy_menu,
                    "g": self.gui,
                    "d": lambda: self.gui(demo=True),
                    "c": self.check,
                }
                result = actions[choice]()
                if result not in (0, 130):
                    print(f"Action exited with code {result}. Review the message above.")
            except (ValueError, OSError, ImportError) as exc:
                print(f"Action could not start: {exc}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        nargs="?",
        default="menu",
        choices=(
            "menu",
            "human",
            "dog",
            "gui",
            "demo",
            "check",
            "scrcpy",
            "firmware",
            "export",
            "calibrate",
        ),
    )
    parser.add_argument(
        "operation",
        nargs="?",
        help="firmware: build/upload/monitor/rebuild; export: human/dog/all; calibrate: auto (default)/manual/reset; scrcpy: preview/modes/benchmark",
    )
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument(
        "--serial-port", help="Use this connected port instead of automatic ESP32 detection"
    )
    parser.add_argument("--source", help="Override the configured tracking camera source")
    parser.add_argument(
        "--source-backend",
        choices=("opencv", "phone_yuv", "phone_mpeg", "phone_h264", "droidcam", "scrcpy"),
    )
    parser.add_argument("--fps", type=int, help="scrcpy only: automatic FPS ceiling (60 minimum)")
    parser.add_argument("--size", help="scrcpy only: capture size, e.g. 1280x720")
    parser.add_argument("--comm", choices=("serial", "udp", "auto", "none"))
    parser.add_argument("--no-comm", action="store_true")
    parser.add_argument(
        "--dry-run", action="store_true", help="Show a direct action's command without starting it"
    )
    args = parser.parse_args(argv)
    allowed = {
        "firmware": ("build", "upload", "monitor", "rebuild"),
        "export": ("human", "dog", "all"),
        "calibrate": (None, "auto", "manual", "reset"),
        "scrcpy": (None, "preview", "modes", "benchmark"),
    }
    if args.action in allowed and args.operation not in allowed[args.action]:
        parser.error(f"{args.action} requires one of: {allowed[args.action]}")
    if args.operation is not None and args.action not in allowed:
        parser.error(f"{args.action} does not take an operation")
    if args.action not in ("human", "dog") and (
        args.source is not None
        or args.source_backend is not None
        or args.comm is not None
        or args.no_comm
    ):
        parser.error(
            "--source, --source-backend, --comm and --no-comm apply only to human/dog tracking actions"
        )
    if args.action != "scrcpy" and (args.fps is not None or args.size is not None):
        parser.error("--fps and --size apply only to scrcpy")
    if args.dry_run and args.action in ("menu", "check"):
        parser.error("--dry-run needs a direct action such as human, gui or firmware upload")
    app = Launcher(config_path=args.config, serial_port=args.serial_port, dry_run=args.dry_run)
    try:
        if args.action in ("human", "dog"):
            return app.track(
                LaunchOptions(
                    target=args.action,
                    source=args.source,
                    source_backend=args.source_backend,
                    comm="none" if args.no_comm else args.comm,
                    serial_port=args.serial_port,
                )
            )
        if args.action == "firmware":
            return app.firmware(args.operation)
        if args.action == "export":
            return app.export(args.operation)
        if args.action == "calibrate":
            return app.calibrate(f"--{args.operation}" if args.operation else None)
        if args.action in ("gui", "demo"):
            return app.gui(demo=args.action == "demo")
        if args.action == "scrcpy":
            return app.scrcpy(args.operation or "preview", fps=args.fps, size=args.size)
        return {"menu": app.menu, "check": app.check}[args.action]()
    except EOFError:
        print("\nInput closed. Exiting launcher.")
        return 0 if args.action == "menu" else 1
    except KeyboardInterrupt:
        print("\nLauncher stopped.")
        return 130
    except (ValueError, OSError, ImportError) as exc:
        print(f"Launcher: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
