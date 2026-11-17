from __future__ import annotations

import importlib
import logging
import os
import secrets
import select
import shlex
import shutil
import socket
import struct
import subprocess
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from src.calibration.camera_model import FrameGeometry
from src.config import ScrcpyConfig
from src.scrcpy_options import select_camera_mode, validate_camera_rate

LOGGER = logging.getLogger(__name__)

_BACKEND_NAME = "SCRCPY_SERVER"
_DEVICE_NAME_BYTES = 64
_STREAM_META_SIZE = 16
_FRAME_META_SIZE = 12
_FLAG_SESSION_MASK = 1 << 63
_FLAG_CONFIG_MASK = 1 << 62
_FLAG_KEYFRAME_MASK = 1 << 61
_PTS_MASK = (1 << 61) - 1
_MAX_PACKET_BYTES = 16 * 1024 * 1024
_MAX_BUFFER_BYTES = 32 * 1024 * 1024
_RECV_CHUNK_BYTES = 256 * 1024
_STATS_LOG_INTERVAL_FRAMES = 120
_FIRST_FRAME_TIMEOUT_S = 2.5
_DRAIN_TIME_BUDGET_S = 0.004
_MAX_DRAIN_CHUNKS = 16
_CAMERA_RATE_WARMUP_S = 3.0
_CAMERA_RATE_WINDOW_S = 5.0
_CAMERA_MIN_DELIVERY_FPS = 59.5
_CAMERA_MAX_BACKLOG_GROWTH_S = 0.250
_LOW_LIGHT_LUMA_EMA_ALPHA = 0.15
_LOW_LIGHT_ACTIVATION_MEAN = 75.0

_CODEC_ID_TO_PYAV: dict[bytes, str] = {
    b"h264": "h264",
    b"h265": "hevc",
    b"hevc": "hevc",
    b"av01": "av1",
    b"vp8\x00": "vp8",
    b"vp9\x00": "vp9",
}


class ScrcpyStreamError(RuntimeError):
    """Raised when scrcpy ADB setup, handshake, or packet framing fails."""


@dataclass(frozen=True, slots=True)
class AdbDevice:
    serial: str
    state: str
    is_tcpip: bool
    details: str = ""


@dataclass(frozen=True, slots=True)
class ScrcpyRuntimeConfig:
    scrcpy_dir: str = ""
    adb_path: str | None = None
    server_path: str | None = None
    server_version: str = "5.0.1"
    adb_serial: str | None = None
    connection_mode: str = "auto"
    tcpip_target: str | None = None
    video_source: str = "camera"
    camera_id: str | None = "0"
    camera_facing: str = "back"
    camera_size: str | None = "1280x720"
    camera_ar: str | None = None
    camera_fps: int = 120
    camera_auto_fps: bool = True
    camera_high_speed: bool = False
    max_fps: float | None = None
    camera_torch: bool = False
    camera_zoom: float | None = None
    capture_orientation: str | None = None
    angle: float | None = None
    video_codec: str = "h264"
    video_bit_rate: int = 16_000_000
    video_encoder: str | None = None
    video_codec_options: str | None = "i-frame-interval=1"
    low_light_boost: bool = False
    low_light_target_mean: float = 130.0
    low_light_max_gain: float = 18.0
    low_light_gamma: float = 0.65
    stay_awake: bool = False
    power_on: bool = True
    cleanup: bool = True
    tunnel_mode: str = "auto"
    port: int = 0
    connect_timeout_s: float = 15.0
    read_timeout_s: float = 0.05
    max_packet_bytes: int = _MAX_PACKET_BYTES
    max_buffer_bytes: int = _MAX_BUFFER_BYTES
    recv_chunk_bytes: int = _RECV_CHUNK_BYTES

    @classmethod
    def from_config(cls, config: ScrcpyConfig) -> ScrcpyRuntimeConfig:
        return cls(
            scrcpy_dir=config.scrcpy_dir,
            adb_path=config.adb_path,
            server_path=config.server_path,
            server_version=config.server_version,
            adb_serial=config.adb_serial,
            connection_mode=config.connection_mode,
            tcpip_target=config.tcpip_target,
            video_source=config.video_source,
            camera_id=config.camera_id,
            camera_facing=config.camera_facing,
            camera_size=config.camera_size,
            camera_ar=config.camera_ar,
            camera_fps=config.camera_fps,
            camera_auto_fps=config.camera_auto_fps,
            camera_high_speed=config.camera_high_speed,
            max_fps=config.max_fps,
            camera_torch=config.camera_torch,
            camera_zoom=config.camera_zoom,
            capture_orientation=config.capture_orientation,
            angle=config.angle,
            video_codec=config.video_codec,
            video_bit_rate=config.video_bit_rate,
            video_encoder=config.video_encoder,
            video_codec_options=config.video_codec_options,
            low_light_boost=config.low_light_boost,
            low_light_target_mean=config.low_light_target_mean,
            low_light_max_gain=config.low_light_max_gain,
            low_light_gamma=config.low_light_gamma,
            stay_awake=config.stay_awake,
            power_on=config.power_on,
            cleanup=config.cleanup,
            tunnel_mode=config.tunnel_mode,
            port=config.port,
            connect_timeout_s=config.connect_timeout_s,
            read_timeout_s=config.read_timeout_s,
        )


class _ScrcpyVideoFrame(Protocol):
    def to_ndarray(self, *, format: str) -> np.ndarray: ...


@dataclass(frozen=True, slots=True)
class _DecodedScrcpyFrame:
    frame: _ScrcpyVideoFrame
    timestamp_ns: int | None


class ScrcpyDecodeAdapter(Protocol):
    def decode(
        self, *, pts: int, payload: bytes, is_config: bool
    ) -> Sequence[np.ndarray | _DecodedScrcpyFrame]: ...

    def close(self) -> None: ...


class PyAvScrcpyDecoder:
    """Decode scrcpy raw elementary video packets with PyAV."""

    def __init__(self, codec_name: str) -> None:
        try:
            av = importlib.import_module("av")
        except ModuleNotFoundError as exc:
            raise RuntimeError("scrcpy source_backend requires PyAV (`pip install av`)") from exc
        pyav_name = "hevc" if codec_name == "h265" else codec_name
        self._av = av
        self._codec = av.CodecContext.create(pyav_name, "r")
        try:
            self._codec.thread_type = "SLICE"
        except (AttributeError, ValueError):
            pass

    def decode(self, *, pts: int, payload: bytes, is_config: bool) -> list[_DecodedScrcpyFrame]:
        if is_config:
            try:
                self._codec.extradata = payload
            except (AttributeError, ValueError):
                LOGGER.debug("PyAV rejected scrcpy codec config extradata", exc_info=True)
            return []
        packet = self._av.Packet(payload)
        packet.pts = int(pts)
        packet.time_base = Fraction(1, 1_000_000)
        decoded = self._codec.decode(packet)
        if not decoded:
            return []
        # Keep pixels in the decoder's native format until read() selects its output.
        # Buffered/reordered output must carry its own PTS, never this input packet's.
        frame = decoded[-1]
        timestamp_ns = (
            int(frame.pts * frame.time_base * 1_000_000_000)
            if frame.pts is not None and frame.time_base is not None
            else None
        )
        return [_DecodedScrcpyFrame(frame, timestamp_ns)]

    def close(self) -> None:
        close = getattr(self._codec, "close", None)
        if close is not None:
            close()


def resolve_scrcpy_tools(config: ScrcpyRuntimeConfig) -> tuple[str, Path]:
    """Locate the ``adb`` executable and ``scrcpy-server`` JAR."""
    repo_root = Path(__file__).resolve().parents[2]
    candidates = []
    if config.scrcpy_dir:
        raw_dir = Path(config.scrcpy_dir)
        candidates.append(raw_dir)
        if not raw_dir.is_absolute():
            candidates.append(repo_root / raw_dir)
    installed_binary = shutil.which("scrcpy")
    if installed_binary:
        candidates.append(Path(installed_binary).parent)
    # Keep the previously documented local bundle as a migration fallback.
    candidates.append(repo_root / ".codex_tools" / "scrcpy-win64-v5.0.1")

    scrcpy_dir = next((p for p in candidates if p.is_dir()), None)

    adb_exe: str | None = config.adb_path
    if not adb_exe and scrcpy_dir is not None:
        for name in ("adb.exe", "adb"):
            candidate = scrcpy_dir / name
            if candidate.is_file():
                adb_exe = str(candidate)
                break
    if not adb_exe:
        adb_exe = shutil.which("adb")
    if not adb_exe:
        raise ScrcpyStreamError(
            "adb executable not found. Configure scrcpy.scrcpy_dir or scrcpy.adb_path."
        )

    server_path: Path | None = Path(config.server_path) if config.server_path else None
    if server_path is None and scrcpy_dir is not None:
        candidate = scrcpy_dir / "scrcpy-server"
        if candidate.is_file():
            server_path = candidate
    if server_path is None:
        env_server = os.environ.get("SCRCPY_SERVER_PATH")
        if env_server:
            server_path = Path(env_server)
    if server_path is None and installed_binary:
        prefix = Path(installed_binary).parent.parent
        shared_server = prefix / "share" / "scrcpy" / "scrcpy-server"
        if shared_server.is_file():
            server_path = shared_server
    if server_path is None or not server_path.is_file():
        raise ScrcpyStreamError(
            "scrcpy-server binary not found. Configure scrcpy.scrcpy_dir or scrcpy.server_path."
        )

    return adb_exe, server_path


def parse_adb_devices(output: str) -> list[AdbDevice]:
    """Parse ``adb devices -l`` output into structured device entries."""
    devices: list[AdbDevice] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("List of devices"):
            continue
        parts = line.split(None, 2)
        if len(parts) < 2:
            continue
        serial, state = parts[0], parts[1]
        details = parts[2] if len(parts) > 2 else ""
        is_tcpip = (":" in serial or "_adb-tls-connect._tcp" in serial) and not serial.startswith(
            "emulator-"
        )
        devices.append(AdbDevice(serial=serial, state=state, is_tcpip=is_tcpip, details=details))
    return devices


def parse_adb_mdns_services(output: str) -> list[str]:
    """Parse ``adb mdns services`` output into connectable ``host:port`` endpoints."""
    tls_connect: list[str] = []
    legacy_adb: list[str] = []
    seen: set[str] = set()
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("List of "):
            continue
        parts = line.split()
        if len(parts) < 3:
            continue
        service_type = parts[1].rstrip(".").lower()
        if service_type not in ("_adb-tls-connect._tcp", "_adb._tcp"):
            continue
        endpoint = parts[2]
        host, sep, port_str = endpoint.rpartition(":")
        if not sep or not host or not port_str.isdigit():
            continue
        port = int(port_str)
        if not (1 <= port <= 65535) or endpoint in seen:
            continue
        seen.add(endpoint)
        if service_type == "_adb-tls-connect._tcp":
            tls_connect.append(endpoint)
        else:
            legacy_adb.append(endpoint)
    return [*tls_connect, *legacy_adb]


def select_adb_device(
    devices: Sequence[AdbDevice],
    *,
    adb_serial: str | None = None,
    connection_mode: str = "auto",
) -> str:
    """Select an online ADB device serial according to ``connection_mode``."""
    online = [d for d in devices if d.state == "device"]
    if adb_serial:
        for dev in online:
            if dev.serial == adb_serial:
                if (connection_mode == "usb" and dev.is_tcpip) or (
                    connection_mode == "tcpip" and not dev.is_tcpip
                ):
                    raise ScrcpyStreamError("Requested device conflicts with connection_mode")
                return dev.serial
        raise ScrcpyStreamError(f"Requested ADB device {adb_serial!r} is not connected/ready")

    if not online:
        raise ScrcpyStreamError(
            "No online ADB devices found. Connect phone over USB or Wireless debugging."
        )

    if connection_mode == "usb":
        usb = [d for d in online if not d.is_tcpip]
        if not usb:
            raise ScrcpyStreamError("No USB ADB device found (connection_mode='usb')")
        candidates = usb

    elif connection_mode == "tcpip":
        tcpip = [d for d in online if d.is_tcpip]
        if not tcpip:
            raise ScrcpyStreamError("No wireless TCP/IP ADB device found (connection_mode='tcpip')")
        candidates = tcpip
    else:
        usb = [d for d in online if not d.is_tcpip]
        candidates = usb or online
    if len(candidates) != 1:
        raise ScrcpyStreamError(
            "Multiple ADB devices match; configure scrcpy.adb_serial explicitly"
        )
    return candidates[0].serial


def parse_scrcpy_size(size_str: str | None) -> tuple[int, int]:
    """Parse ``WIDTHxHEIGHT`` strings; return ``(0, 0)`` if unset or invalid."""
    if not size_str or "x" not in size_str.lower():
        return (0, 0)
    w_str, _, h_str = size_str.lower().partition("x")
    try:
        return (int(w_str.strip()), int(h_str.strip()))
    except ValueError:
        return (0, 0)


_ORIENTATION_ROTATE_CODES: dict[str, int] = {
    "90": cv2.ROTATE_90_COUNTERCLOCKWISE,
    "180": cv2.ROTATE_180,
    "270": cv2.ROTATE_90_CLOCKWISE,
}
_ORIENTATION_QUARTER_TURNS = {"0": 0, "90": 3, "180": 2, "270": 1}


def apply_scrcpy_orientation(frame: np.ndarray, orientation: str | None) -> np.ndarray:
    """Apply a scrcpy ``capture_orientation`` transform to a host BGR frame."""
    if not orientation:
        return frame
    key = orientation.strip().lower()
    if not key or key == "0":
        return frame
    if key == "flip0":
        return np.ascontiguousarray(cv2.flip(frame, 1))
    if key == "flip180":
        return np.ascontiguousarray(cv2.flip(frame, 0))
    flipped = key.startswith("flip")
    angle = key[4:] if flipped else key
    rotate_code = _ORIENTATION_ROTATE_CODES.get(angle)
    if rotate_code is None:
        raise ScrcpyStreamError(f"Unsupported scrcpy capture_orientation: {orientation!r}")
    base = cv2.flip(frame, 1) if flipped else frame
    return np.ascontiguousarray(cv2.rotate(base, rotate_code))


def build_low_light_lut(gain: float, gamma: float) -> np.ndarray:
    """Build a 256-entry uint8 gain+gamma LUT for dark high-speed frames."""
    eff_gain = max(float(gain), 1.0)
    eff_gamma = max(float(gamma), 1e-3)
    x = np.arange(256, dtype=np.float32) / 255.0
    scaled = np.clip(x * eff_gain, 0.0, 1.0)
    lut = np.clip(np.power(scaled, eff_gamma) * 255.0, 0.0, 255.0)
    return np.rint(lut).astype(np.uint8)


def build_scrcpy_server_args(
    config: ScrcpyRuntimeConfig,
    *,
    scid: str,
    tunnel_forward: bool,
) -> list[str]:
    """Build key=value arguments for ``com.genymobile.scrcpy.Server``."""
    validate_camera_rate(config)
    args: list[str] = [
        f"scid={scid}",
        "log_level=info",
        "video=true",
        "audio=false",
        "control=false",
        "downsize_on_error=false",
        f"video_source={config.video_source}",
        f"video_codec={config.video_codec}",
        f"video_bit_rate={int(config.video_bit_rate)}",
    ]
    if config.video_encoder:
        args.append(f"video_encoder={config.video_encoder}")
    if config.video_codec_options:
        args.append(f"video_codec_options={config.video_codec_options}")
    if config.max_fps is not None and config.max_fps > 0:
        max_fps_val = int(config.max_fps) if float(config.max_fps).is_integer() else config.max_fps
        args.append(f"max_fps={max_fps_val}")

    if config.video_source == "camera":
        if config.camera_id is not None and str(config.camera_id).strip():
            args.append(f"camera_id={str(config.camera_id).strip()}")
        else:
            args.append(f"camera_facing={config.camera_facing}")
        if config.camera_size:
            args.append(f"camera_size={config.camera_size}")
        elif config.camera_ar:
            args.append(f"camera_ar={config.camera_ar}")
        if config.camera_fps > 0:
            args.append(f"camera_fps={int(config.camera_fps)}")
        if config.camera_high_speed:
            args.append("camera_high_speed=true")
        if config.camera_torch:
            args.append("camera_torch=true")
        if config.camera_zoom is not None:
            args.append(f"camera_zoom={config.camera_zoom:g}")

    # Applying capture_orientation in scrcpy-server inserts an OpenGL SurfaceTexture
    # filter that drops CameraConstrainedHighSpeedCaptureSession down to ~30 FPS.
    # For high-speed camera streams, omit it server-side and transform on the host.
    if config.capture_orientation and not (
        config.camera_high_speed and config.video_source == "camera"
    ):
        args.append(f"capture_orientation={config.capture_orientation}")
    if config.angle is not None:
        args.append(f"angle={config.angle:g}")
    if config.stay_awake:
        args.append("stay_awake=true")
    if not config.power_on:
        args.append("power_on=false")
    # Disable the server's async CleanUp thread so reconnects don't race with jar unlink;
    # _close_session() removes this instance's private JAR synchronously when cleanup is True.
    args.append("cleanup=false")
    if tunnel_forward:
        args.append("tunnel_forward=true")
    return args


def parse_scrcpy_stream_header(data: bytes) -> tuple[str, int, int, int]:
    """Decode the 16-byte scrcpy 5.x stream header into ``(pyav_codec, flags, w, h)``."""
    if len(data) != _STREAM_META_SIZE:
        raise ScrcpyStreamError(f"Expected {_STREAM_META_SIZE}-byte stream header, got {len(data)}")
    codec_id, flags, width, height = struct.unpack(">4sIII", data)
    pyav_codec = _CODEC_ID_TO_PYAV.get(codec_id)
    if pyav_codec is None:
        raise ScrcpyStreamError(f"Unsupported scrcpy codec ID: {codec_id!r}")
    if width <= 0 or height <= 0:
        raise ScrcpyStreamError(f"Invalid scrcpy stream dimensions: {width}x{height}")
    return pyav_codec, flags, width, height


def parse_scrcpy_frame_header(data: bytes) -> tuple[int, bool, bool, int]:
    """Decode a 12-byte scrcpy frame header into ``(pts_us, is_cfg, is_key, size)``."""
    if len(data) != _FRAME_META_SIZE:
        raise ScrcpyStreamError(f"Expected {_FRAME_META_SIZE}-byte frame header, got {len(data)}")
    pts_and_flags, payload_len = struct.unpack(">QI", data)
    if pts_and_flags & _FLAG_SESSION_MASK:
        raise ScrcpyStreamError("scrcpy stream session changed; reconnect required")
    is_config = bool(pts_and_flags & _FLAG_CONFIG_MASK)
    is_keyframe = bool(pts_and_flags & _FLAG_KEYFRAME_MASK)
    pts_us = pts_and_flags & _PTS_MASK
    return pts_us, is_config, is_keyframe, payload_len


class ScrcpyCaptureSource:
    """OpenCV-like capture source reading raw scrcpy 5.x camera/display video streams."""

    def __init__(
        self,
        config: ScrcpyRuntimeConfig | None = None,
        *,
        decoder: ScrcpyDecodeAdapter | None = None,
        connect_on_init: bool = True,
    ) -> None:
        self._config = config or ScrcpyRuntimeConfig()
        self._requested_config = self._config
        self._remote_server_path = f"/data/local/tmp/taff-scrcpy-{secrets.token_hex(4)}.jar"
        self._active_scid: str | None = None
        self._injected_decoder = decoder is not None
        self._decoder: ScrcpyDecodeAdapter | None = decoder
        self._sock: socket.socket | None = None
        self._server_proc: subprocess.Popen[bytes] | None = None
        self._adb_exe: str | None = None
        self._active_serial: str | None = None
        self._active_tunnel_spec: tuple[str, str] | None = None  # ("reverse"|"forward", spec)
        self._recv_buffer = bytearray()
        self._released = False
        self._socket_injected = False
        self._stream_width, self._stream_height = parse_scrcpy_size(self._config.camera_size)
        self._last_frame_shape: tuple[int, int] | None = None
        self._frame_geometry: FrameGeometry | None = None
        self._frame_timing: tuple[int | None, str] = (None, "unknown")
        self._first_frame_received = False
        self._luma_ema: float | None = None
        self._cached_lut_key: tuple[float, float] | None = None
        self._cached_lut: np.ndarray | None = None
        self._stats_start_s: float | None = None
        self._stats_frames = 0
        self._rate_warmup_start_s: float | None = None
        self._rate_window_start_s: float | None = None
        self._rate_delivered_frames = 0
        self._rate_unique_frames = 0
        self._rate_seen_pts: set[int] = set()
        self._rate_anchor: tuple[float, int] | None = None
        self._stream_failures = 0
        self._last_failure_log_s = 0.0
        self.last_error: str | None = None

        if connect_on_init:
            try:
                self._connect()
            except (
                OSError,
                EOFError,
                subprocess.SubprocessError,
                ScrcpyStreamError,
                ValueError,
            ) as exc:
                self.last_error = str(exc) or exc.__class__.__name__
                LOGGER.warning("Initial scrcpy connection failed: %s", self.last_error)
                self._close_session()

    @classmethod
    def from_socket(
        cls,
        sock: socket.socket,
        config: ScrcpyRuntimeConfig | None = None,
        *,
        decoder: ScrcpyDecodeAdapter | None = None,
        stream_width: int = 0,
        stream_height: int = 0,
    ) -> ScrcpyCaptureSource:
        """Build a source directly from an already-connected socket for unit tests."""
        runtime_cfg = config or ScrcpyRuntimeConfig(low_light_boost=False)
        source = cls(
            runtime_cfg,
            decoder=decoder or PyAvScrcpyDecoder(runtime_cfg.video_codec),
            connect_on_init=False,
        )
        source._sock = sock
        source._socket_injected = True
        if stream_width > 0 and stream_height > 0:
            source._stream_width = stream_width
            source._stream_height = stream_height
        return source

    def isOpened(self) -> bool:
        return not self._released and self._sock is not None

    @property
    def frame_geometry(self) -> FrameGeometry | None:
        """Transform from pre-orientation source axes to the last returned frame."""
        return self._frame_geometry

    @property
    def frame_timing(self) -> tuple[int | None, str]:
        """Last returned decoded PTS; Android presentation time is a source clock."""
        return self._frame_timing

    def getBackendName(self) -> str:
        return _BACKEND_NAME

    def get(self, prop_id: int) -> float:
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            if self._last_frame_shape is not None:
                return float(self._last_frame_shape[1])
            return float(self._stream_width)
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            if self._last_frame_shape is not None:
                return float(self._last_frame_shape[0])
            return float(self._stream_height)
        if prop_id == cv2.CAP_PROP_FPS:
            if self._config.max_fps is not None and self._config.max_fps > 0:
                if self._config.video_source == "camera":
                    return float(min(self._config.max_fps, self._config.camera_fps))
                return float(self._config.max_fps)
            return float(self._config.camera_fps)
        if prop_id == cv2.CAP_PROP_BUFFERSIZE:
            return 1.0
        return 0.0

    def set(self, prop_id: int, value: float) -> bool:
        return prop_id in (
            cv2.CAP_PROP_BUFFERSIZE,
            cv2.CAP_PROP_FRAME_WIDTH,
            cv2.CAP_PROP_FRAME_HEIGHT,
            cv2.CAP_PROP_FPS,
        )

    def read(self) -> tuple[bool, np.ndarray | None]:
        self._frame_timing = (None, "unknown")
        if self._released:
            return False, None
        try:
            if self._sock is None:
                if self._socket_injected:
                    return False, None
                self._connect()
            frame = self._read_latest_frame()
        except (
            EOFError,
            OSError,
            subprocess.SubprocessError,
            ScrcpyStreamError,
            ValueError,
        ) as exc:
            self._record_stream_failure(exc)
            self._close_session()
            return False, None
        if frame is None:
            return False, None
        if self._stream_failures:
            LOGGER.info("scrcpy stream recovered after %d failures", self._stream_failures)
            self._stream_failures = 0
        self._check_camera_delivery_rate()
        self._record_stats()
        return True, frame

    def release(self) -> None:
        self._released = True
        self._frame_timing = (None, "unknown")
        self._close_session()
        if self._decoder is not None:
            self._decoder.close()
            self._decoder = None

    def _connect(self) -> None:
        self._config = self._requested_config
        validate_camera_rate(self._config)
        adb_exe, server_path = resolve_scrcpy_tools(self._config)
        self._adb_exe = adb_exe
        devices_out = self._run_adb(adb_exe, ["devices", "-l"], timeout_s=5.0)
        devices = parse_adb_devices(devices_out)
        matching = [
            d
            for d in devices
            if d.state == "device"
            and (self._config.connection_mode != "tcpip" or d.is_tcpip)
            and (not self._config.adb_serial or d.serial == self._config.adb_serial)
        ]
        if self._config.connection_mode != "usb" and not matching:
            if self._config.tcpip_target:
                try:
                    self._ensure_tcpip_connected(adb_exe, self._config.tcpip_target)
                except (OSError, subprocess.SubprocessError, ScrcpyStreamError):
                    LOGGER.debug("Configured wireless endpoint unavailable; checking discovery")
            devices_out = self._run_adb(adb_exe, ["devices", "-l"], timeout_s=5.0)
            devices = parse_adb_devices(devices_out)
            if not any(
                d.state == "device"
                and d.is_tcpip
                and (not self._config.adb_serial or d.serial == self._config.adb_serial)
                for d in devices
            ):
                self._try_auto_connect_mdns(adb_exe)
            devices_out = self._run_adb(adb_exe, ["devices", "-l"], timeout_s=5.0)
            devices = parse_adb_devices(devices_out)
        serial = select_adb_device(
            devices,
            adb_serial=self._config.adb_serial,
            connection_mode=self._config.connection_mode,
        )
        self._active_serial = serial

        self._run_adb(
            adb_exe,
            ["-s", serial, "push", str(server_path), self._remote_server_path],
            timeout_s=12.0,
        )
        if self._config.video_source == "camera" and self._config.camera_auto_fps:
            listing = self._run_adb(
                adb_exe,
                [
                    "-s",
                    serial,
                    "shell",
                    self._server_command(["list_camera_sizes=true", "cleanup=false"]),
                ],
                timeout_s=15.0,
            )
            self._config = select_camera_mode(listing, self._config)
        LOGGER.info(
            "scrcpy selected %s at %d FPS (high-speed=%s); actual rate must be measured",
            self._config.camera_size,
            self._config.camera_fps,
            self._config.camera_high_speed,
        )

        scid = f"{secrets.randbits(31):08x}"
        self._active_scid = scid
        tunnel_mode = self._config.tunnel_mode
        if tunnel_mode in ("auto", "reverse"):
            try:
                sock = self._connect_via_reverse(adb_exe, serial, scid)
                self._finish_handshake(sock, expect_dummy_byte=False)
                return
            except (OSError, EOFError, subprocess.SubprocessError, ScrcpyStreamError) as exc:
                self._close_session()
                if tunnel_mode == "reverse":
                    raise
                LOGGER.warning("adb reverse failed (%s); falling back to adb forward", exc)
                # Session cleanup removes our private JAR; forward retry needs it again.
                self._run_adb(
                    adb_exe,
                    ["-s", serial, "push", str(server_path), self._remote_server_path],
                    timeout_s=12.0,
                )
                self._active_scid = scid

        sock = self._connect_via_forward(adb_exe, serial, scid)
        self._finish_handshake(sock, expect_dummy_byte=True)

    def _ensure_tcpip_connected(self, adb_exe: str, target: str) -> None:
        devices = parse_adb_devices(self._run_adb(adb_exe, ["devices", "-l"], timeout_s=5.0))
        if any(d.serial == target and d.state == "device" for d in devices):
            return
        self._run_adb(adb_exe, ["connect", target], timeout_s=8.0)

    def _try_auto_connect_mdns(self, adb_exe: str) -> None:
        try:
            mdns_out = self._run_adb(adb_exe, ["mdns", "services"], timeout_s=4.0)
        except (OSError, subprocess.SubprocessError, ScrcpyStreamError):
            return
        targets = parse_adb_mdns_services(mdns_out)
        if len(targets) > 1:
            raise ScrcpyStreamError(
                "Multiple wireless services found; configure scrcpy.tcpip_target"
            )
        for target in targets:
            try:
                self._run_adb(adb_exe, ["connect", target], timeout_s=5.0)
            except (OSError, subprocess.SubprocessError, ScrcpyStreamError):
                continue

    def _connect_via_reverse(self, adb_exe: str, serial: str, scid: str) -> socket.socket:
        listener = socket.create_server(("127.0.0.1", int(self._config.port)))
        local_port = listener.getsockname()[1]
        remote_sock = f"localabstract:scrcpy_{scid}"
        try:
            self._run_adb(
                adb_exe,
                ["-s", serial, "reverse", remote_sock, f"tcp:{local_port}"],
                timeout_s=5.0,
            )
            self._active_tunnel_spec = ("reverse", remote_sock)
            self._start_server_process(adb_exe, serial, scid=scid, tunnel_forward=False)
            deadline = time.monotonic() + self._config.connect_timeout_s
            listener.settimeout(0.2)
            while time.monotonic() < deadline:
                if self._server_proc is not None and self._server_proc.poll() is not None:
                    raise ScrcpyStreamError(
                        f"scrcpy-server exited prematurely (code {self._server_proc.returncode})"
                    )
                try:
                    sock, _ = listener.accept()
                    return sock
                except TimeoutError:
                    continue
            raise ScrcpyStreamError("Timed out waiting for scrcpy-server reverse connection")
        finally:
            listener.close()

    def _connect_via_forward(self, adb_exe: str, serial: str, scid: str) -> socket.socket:
        local_port = int(self._config.port)
        if local_port <= 0:
            with socket.create_server(("127.0.0.1", 0)) as probe:
                local_port = probe.getsockname()[1]
        remote_sock = f"localabstract:scrcpy_{scid}"
        self._run_adb(
            adb_exe,
            ["-s", serial, "forward", f"tcp:{local_port}", remote_sock],
            timeout_s=5.0,
        )
        self._active_tunnel_spec = ("forward", f"tcp:{local_port}")
        self._start_server_process(adb_exe, serial, scid=scid, tunnel_forward=True)

        deadline = time.monotonic() + self._config.connect_timeout_s
        while time.monotonic() < deadline:
            if self._server_proc is not None and self._server_proc.poll() is not None:
                raise ScrcpyStreamError(
                    f"scrcpy-server exited prematurely (code {self._server_proc.returncode})"
                )
            try:
                sock = socket.create_connection(("127.0.0.1", local_port), timeout=1.0)
                sock.settimeout(self._config.connect_timeout_s)
                dummy = sock.recv(1)
                if dummy:
                    self._recv_buffer.extend(dummy)
                    return sock
                sock.close()
            except OSError:
                pass
            time.sleep(0.1)
        raise ScrcpyStreamError(f"Timed out waiting for scrcpy-server on forward port {local_port}")

    def _start_server_process(
        self,
        adb_exe: str,
        serial: str,
        *,
        scid: str,
        tunnel_forward: bool,
    ) -> None:
        args = build_scrcpy_server_args(self._config, scid=scid, tunnel_forward=tunnel_forward)
        shell_cmd = self._server_command(args)
        proc = subprocess.Popen(
            [adb_exe, "-s", serial, "shell", shell_cmd],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        self._server_proc = proc
        if proc.stdout is not None:
            threading.Thread(
                target=self._drain_server_output,
                args=(proc.stdout,),
                name="ScrcpyServerLog",
                daemon=True,
            ).start()

    def _server_command(self, args: Sequence[str]) -> str:
        return f"CLASSPATH={shlex.quote(self._remote_server_path)} " + shlex.join(
            ["app_process", "/", "com.genymobile.scrcpy.Server", self._config.server_version, *args]
        )

    @staticmethod
    def _drain_server_output(pipe) -> None:
        try:
            for raw_line in pipe:
                text = raw_line.decode("utf-8", "replace").strip()
                if text:
                    LOGGER.debug("scrcpy-server: %s", text)
        except Exception:
            pass
        finally:
            try:
                pipe.close()
            except Exception:
                pass

    def _finish_handshake(self, sock: socket.socket, *, expect_dummy_byte: bool) -> None:
        self._sock = sock
        try:
            sock.settimeout(self._config.connect_timeout_s)
            if expect_dummy_byte:
                self._read_exact(1)
            device_bytes = self._read_exact(_DEVICE_NAME_BYTES)
            device_name = device_bytes.split(b"\x00", 1)[0].decode("utf-8", "replace")
            stream_header = self._read_exact(_STREAM_META_SIZE)
            codec_name, _flags, width, height = parse_scrcpy_stream_header(stream_header)
        except Exception:
            self._close_socket()
            raise

        self._stream_width = width
        self._stream_height = height
        self._first_frame_received = False
        self._luma_ema = None
        if not self._injected_decoder:
            if self._decoder is not None:
                self._decoder.close()
            self._decoder = PyAvScrcpyDecoder(codec_name)
        sock.settimeout(self._config.read_timeout_s)
        self.last_error = None
        LOGGER.info(
            "scrcpy stream connected: device=%s serial=%s codec=%s size=%dx%d",
            device_name,
            self._active_serial,
            codec_name,
            width,
            height,
        )

    def _read_exact(self, n: int) -> bytes:
        while len(self._recv_buffer) < n:
            if not self._recv_into_buffer(timeout_s=self._config.connect_timeout_s):
                raise EOFError(f"Timed out waiting for {n} handshake bytes from scrcpy")
        data = bytes(self._recv_buffer[:n])
        del self._recv_buffer[:n]
        return data

    def _read_latest_frame(self) -> np.ndarray | None:
        latest_frame: np.ndarray | _DecodedScrcpyFrame | None = None
        initial_wait = not self._first_frame_received
        wait_deadline = time.monotonic() + (
            max(self._config.read_timeout_s, _FIRST_FRAME_TIMEOUT_S)
            if initial_wait
            else self._config.read_timeout_s
        )
        while latest_frame is None:
            decoded = self._decode_available_frames(
                deadline_s=min(wait_deadline, time.monotonic() + _DRAIN_TIME_BUDGET_S)
            )
            if decoded is not None:
                latest_frame = decoded
                break
            timeout_s = wait_deadline - time.monotonic()
            if timeout_s <= 0.0:
                return None
            # A codec-config packet may exhaust the decode slice without producing
            # pixels. Consume already-complete media before waiting for more bytes.
            if len(self._recv_buffer) >= _FRAME_META_SIZE:
                _, _, _, payload_len = parse_scrcpy_frame_header(
                    bytes(self._recv_buffer[:_FRAME_META_SIZE])
                )
                if len(self._recv_buffer) >= _FRAME_META_SIZE + payload_len:
                    continue
            if not self._recv_into_buffer(timeout_s=timeout_s):
                return None

        # A 60/120 FPS producer may keep the socket readable forever. Bound catch-up
        # by both wall time and reads so capture can publish while input continues.
        drain_deadline = time.monotonic() + _DRAIN_TIME_BUDGET_S
        newer = self._decode_available_frames(deadline_s=drain_deadline)
        if newer is not None:
            latest_frame = newer
        for _ in range(_MAX_DRAIN_CHUNKS):
            if time.monotonic() >= drain_deadline or not self._recv_into_buffer(timeout_s=0.0):
                break
            newer = self._decode_available_frames(deadline_s=drain_deadline)
            if newer is not None:
                latest_frame = newer

        if isinstance(latest_frame, _DecodedScrcpyFrame):
            timestamp_ns = latest_frame.timestamp_ns
            timing = (
                (timestamp_ns, "android_media_presentation")
                if timestamp_ns is not None
                else (None, "unknown")
            )
            frame = latest_frame.frame.to_ndarray(format="bgr24")
        else:
            timing = (None, "unknown")
            frame = latest_frame
        self._first_frame_received = True
        processed = self._postprocess_frame(_coerce_bgr(frame))
        self._last_frame_shape = processed.shape[:2]
        self._frame_timing = timing
        return processed

    def _postprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        host_orientation = self._config.camera_high_speed and self._config.video_source == "camera"
        key = (self._config.capture_orientation or "0").strip().lower() or "0"
        reflected = key.startswith("flip")
        angle = key[4:] if reflected else key
        if angle not in _ORIENTATION_QUARTER_TURNS:
            raise ScrcpyStreamError(f"Unsupported scrcpy capture_orientation: {key!r}")
        rotation = _ORIENTATION_QUARTER_TURNS[angle]
        source_size = (frame.shape[1], frame.shape[0])
        if not host_orientation and rotation % 2:
            source_size = source_size[::-1]
        if host_orientation:
            frame = apply_scrcpy_orientation(frame, self._config.capture_orientation)
        output_size = (frame.shape[1], frame.shape[0])
        geometry = self._frame_geometry
        if (
            geometry is None
            or geometry.source_size != source_size
            or geometry.output_size != output_size
            or geometry.rotation_quarter_turns != rotation
            or geometry.reflected != reflected
        ):
            self._frame_geometry = FrameGeometry.letterbox(
                source_size,
                output_size,
                rotation_quarter_turns=rotation,
                reflected=reflected,
            )
        if self._config.low_light_boost:
            sample_mean = float(frame[::8, ::8].mean())
            self._luma_ema = (
                sample_mean
                if self._luma_ema is None
                else (
                    _LOW_LIGHT_LUMA_EMA_ALPHA * sample_mean
                    + (1.0 - _LOW_LIGHT_LUMA_EMA_ALPHA) * self._luma_ema
                )
            )
            if self._luma_ema < _LOW_LIGHT_ACTIVATION_MEAN:
                norm_target = float(np.clip(self._config.low_light_target_mean / 255.0, 0.05, 0.95))
                norm_mean = max(self._luma_ema / 255.0, 1e-3)
                gamma = max(float(self._config.low_light_gamma), 1e-3)
                linear_needed = (norm_target ** (1.0 / gamma)) / norm_mean
                gain = float(np.clip(linear_needed, 1.0, self._config.low_light_max_gain))
                lut_key = (round(gain, 1), round(gamma, 3))
                if self._cached_lut_key != lut_key or self._cached_lut is None:
                    self._cached_lut = build_low_light_lut(lut_key[0], self._config.low_light_gamma)
                    self._cached_lut_key = lut_key
                frame = cv2.LUT(frame, self._cached_lut)
        return frame

    def _decode_available_frames(
        self, *, deadline_s: float | None = None
    ) -> np.ndarray | _DecodedScrcpyFrame | None:
        if self._decoder is None:
            raise ScrcpyStreamError("scrcpy decoder is not initialized")
        latest: np.ndarray | _DecodedScrcpyFrame | None = None
        while True:
            packet = self._pop_one_packet()
            if packet is None:
                return latest
            pts_us, is_config, payload = packet
            frames = self._decoder.decode(pts=pts_us, payload=payload, is_config=is_config)
            if frames:
                latest = frames[-1]
            if deadline_s is not None and time.monotonic() >= deadline_s:
                return latest

    def _pop_one_packet(self) -> tuple[int, bool, bytes] | None:
        if len(self._recv_buffer) < _FRAME_META_SIZE:
            return None
        pts_us, is_config, _is_key, payload_len = parse_scrcpy_frame_header(
            bytes(self._recv_buffer[:_FRAME_META_SIZE])
        )
        if payload_len <= 0:
            raise ScrcpyStreamError("scrcpy sent empty packet")
        if payload_len > self._config.max_packet_bytes:
            raise ScrcpyStreamError(f"scrcpy packet too large: {payload_len}")
        total_len = _FRAME_META_SIZE + payload_len
        if len(self._recv_buffer) < total_len:
            return None
        payload = bytes(self._recv_buffer[_FRAME_META_SIZE:total_len])
        del self._recv_buffer[:total_len]
        return pts_us, is_config, payload

    def _recv_into_buffer(self, *, timeout_s: float) -> bool:
        if self._sock is None:
            return False
        if timeout_s <= 0.0:
            readable, _, _ = select.select([self._sock], [], [], 0.0)
            if not readable:
                return False
            self._sock.settimeout(0.0)
        else:
            self._sock.settimeout(timeout_s)
        try:
            data = self._sock.recv(self._config.recv_chunk_bytes)
        except (TimeoutError, BlockingIOError):
            return False
        if not data:
            raise EOFError("scrcpy socket closed")
        self._recv_buffer.extend(data)
        if len(self._recv_buffer) > self._config.max_buffer_bytes:
            raise ScrcpyStreamError(f"scrcpy receive buffer too large: {len(self._recv_buffer)}")
        return True

    def _check_camera_delivery_rate(self) -> None:
        if self._config.video_source != "camera":
            return
        now_s = time.monotonic()
        if self._rate_warmup_start_s is None:
            self._rate_warmup_start_s = now_s
        if now_s - self._rate_warmup_start_s < _CAMERA_RATE_WARMUP_S:
            return
        timestamp_ns, _ = self._frame_timing
        if timestamp_ns is not None:
            if self._rate_anchor is None:
                self._rate_anchor = now_s, timestamp_ns
            else:
                # Compare durations within each clock, never their unrelated epochs.
                anchor_host_s, anchor_pts_ns = self._rate_anchor
                source_elapsed_s = (timestamp_ns - anchor_pts_ns) / 1_000_000_000
                host_elapsed_s = now_s - anchor_host_s
                backlog_growth_s = host_elapsed_s - source_elapsed_s
                if backlog_growth_s > _CAMERA_MAX_BACKLOG_GROWTH_S:
                    raise RuntimeError(
                        "scrcpy camera backlog grew by "
                        f"{backlog_growth_s * 1000:.0f} ms after warm-up "
                        "(maximum added backlog 250 ms); "
                        "host delivery is falling behind decoded source PTS progress."
                    )
        if self._rate_window_start_s is None:
            self._rate_window_start_s = now_s
            if timestamp_ns is not None:
                self._rate_seen_pts.add(timestamp_ns)
            return
        self._rate_delivered_frames += 1
        if timestamp_ns is not None and timestamp_ns not in self._rate_seen_pts:
            self._rate_seen_pts.add(timestamp_ns)
            self._rate_unique_frames += 1
        elapsed_s = now_s - self._rate_window_start_s
        if elapsed_s < _CAMERA_RATE_WINDOW_S:
            return
        delivered_fps = self._rate_delivered_frames / elapsed_s
        unique_fps = self._rate_unique_frames / elapsed_s if self._rate_seen_pts else None
        if delivered_fps < _CAMERA_MIN_DELIVERY_FPS or (
            unique_fps is not None and unique_fps < _CAMERA_MIN_DELIVERY_FPS
        ):
            unique_rate = f"{unique_fps:.1f}" if unique_fps is not None else "unknown"
            # Terminal runtime failure: retrying the same nominal mode cannot fix a
            # camera/encoder/Wi-Fi path that continuously delivers below 60 FPS.
            raise RuntimeError(
                "scrcpy camera failed the 60 FPS minimum after warm-up: "
                f"delivered_fps={delivered_fps:.1f} unique_pts_fps={unique_rate} "
                f"over {elapsed_s:.1f}s (minimum tolerated {_CAMERA_MIN_DELIVERY_FPS:.1f}). "
                "Choose a camera mode/encoder and wireless link that sustain at least 60 FPS."
            )
        self._rate_window_start_s = now_s
        self._rate_delivered_frames = 0
        self._rate_unique_frames = 0
        self._rate_seen_pts.clear()
        if timestamp_ns is not None:
            self._rate_seen_pts.add(timestamp_ns)

    def _record_stats(self) -> None:
        now_s = cv2.getTickCount() / cv2.getTickFrequency()
        if self._stats_start_s is None:
            self._stats_start_s = now_s
            self._stats_frames = 1
            return
        self._stats_frames += 1
        if self._stats_frames < _STATS_LOG_INTERVAL_FRAMES:
            return
        elapsed = max(now_s - self._stats_start_s, 1e-9)
        LOGGER.info("scrcpy stream: delivered_fps=%.1f", self._stats_frames / elapsed)
        self._stats_start_s = now_s
        self._stats_frames = 0

    def _record_stream_failure(self, exc: Exception) -> None:
        self._frame_timing = (None, "unknown")
        self._first_frame_received = False
        self._stats_start_s = None
        self._stats_frames = 0
        self._rate_warmup_start_s = None
        self._rate_window_start_s = None
        self._rate_delivered_frames = 0
        self._rate_unique_frames = 0
        self._rate_seen_pts.clear()
        self._rate_anchor = None
        decoder = self._decoder
        self._decoder = None
        if decoder is not None:
            try:
                decoder.close()
            except Exception:
                LOGGER.debug("Failed closing scrcpy decoder after stream failure", exc_info=True)
        self._stream_failures += 1
        now_s = time.monotonic()
        if self._stream_failures == 1 or now_s - self._last_failure_log_s >= 2.0:
            LOGGER.warning(
                "scrcpy stream failed; reconnecting later: %s (failures=%d)",
                exc,
                self._stream_failures,
            )
            self._last_failure_log_s = now_s

    def _close_socket(self) -> None:
        sock = self._sock
        self._sock = None
        self._recv_buffer.clear()
        if sock is None:
            return
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        sock.close()

    def _close_session(self) -> None:
        self._close_socket()
        proc = self._server_proc
        self._server_proc = None
        if proc is not None:
            try:
                proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                try:
                    proc.terminate()
                    proc.wait(timeout=0.5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            except Exception:
                pass
        if self._adb_exe and self._active_serial:
            if self._active_tunnel_spec is not None:
                kind, spec = self._active_tunnel_spec
                self._active_tunnel_spec = None
                try:
                    subprocess.run(
                        [self._adb_exe, "-s", self._active_serial, kind, "--remove", spec],
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        check=False,
                        timeout=2.0,
                    )
                except Exception:
                    pass
            cleanup_cmd = "true"
            if self._active_scid:
                pattern = f"[c]om.genymobile.scrcpy.Server .*scid={self._active_scid}"
                cleanup_cmd = f"pkill -f {shlex.quote(pattern)} >/dev/null 2>&1 || true"
            if self._config.cleanup:
                cleanup_cmd = f"{cleanup_cmd}; rm -f {shlex.quote(self._remote_server_path)}"
            try:
                subprocess.run(
                    [self._adb_exe, "-s", self._active_serial, "shell", cleanup_cmd],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    check=False,
                    timeout=3.0,
                )
            except Exception:
                pass
        self._active_tunnel_spec = None
        self._active_scid = None

    @staticmethod
    def _run_adb(adb_exe: str, args: Sequence[str], *, timeout_s: float) -> str:
        proc = subprocess.run(
            [adb_exe, *args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_s,
        )
        if proc.returncode != 0:
            msg = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
            raise ScrcpyStreamError(f"adb {' '.join(args[:3])} failed: {msg}")
        return proc.stdout


def _coerce_bgr(frame: np.ndarray) -> np.ndarray:
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ScrcpyStreamError(
            f"scrcpy decoder returned invalid frame {frame.shape} {frame.dtype}"
        )
    if not frame.flags.c_contiguous:
        return np.ascontiguousarray(frame)
    return frame
