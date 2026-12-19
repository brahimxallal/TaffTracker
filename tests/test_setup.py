from __future__ import annotations

import importlib
import json
import subprocess
from pathlib import Path

import pytest

setup = importlib.import_module("scripts.setup")
ROOT = Path(__file__).resolve().parents[1]

GTX_1650_SUPER = "NVIDIA GeForce GTX 1650 SUPER, 581.57, 7.5, 4096\n"


def done(stdout: str = "", returncode: int = 0, stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess([], returncode, stdout=stdout, stderr=stderr)


def gpu(**overrides) -> object:
    values = {
        "index": 0,
        "name": "NVIDIA GeForce RTX 3060",
        "driver": "581.57",
        "compute": (8, 6),
        "memory_mib": 12288,
    }
    values.update(overrides)
    return setup.Gpu(**values)


# -- nvidia-smi parsing ------------------------------------------------------


def test_parses_gpu_line():
    (card,) = setup.parse_nvidia_smi(GTX_1650_SUPER)
    assert card == setup.Gpu(0, "NVIDIA GeForce GTX 1650 SUPER", "581.57", (7, 5), 4096)
    assert card.driver_major == 581
    assert card.compute_text == "7.5"


def test_parses_several_gpus_names_with_commas_and_missing_values():
    text = "\nTesla T4, 580.65.06, 7.5, [N/A]\nOdd, Name GPU, 590.10, 12.0, 32607\n\n"
    first, second = setup.parse_nvidia_smi(text)
    assert first.memory_mib is None and first.compute == (7, 5)
    assert second.index == 1 and second.name == "Odd, Name GPU" and second.compute == (12, 0)


def test_parses_fallback_query_without_compute():
    (card,) = setup.parse_nvidia_smi("Quadro P1000, 470.82, 4096", with_compute=False)
    assert card.compute is None and card.memory_mib == 4096 and card.driver_major == 470


def test_ignores_malformed_lines():
    assert setup.parse_nvidia_smi("garbage\n, , , \n") == []


def test_detect_without_nvidia_smi_reports_no_gpu(monkeypatch):
    monkeypatch.setattr(setup.shutil, "which", lambda name: None)
    monkeypatch.setattr(setup.os, "name", "posix")
    assert setup.detect_gpus(run=pytest.fail).status == "none"


def test_detect_falls_back_when_compute_query_is_unknown(monkeypatch):
    monkeypatch.setattr(setup.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if "compute_cap" in command[1]:
            return done(returncode=2, stdout='Field "compute_cap" is not a valid field to query.')
        return done("Quadro P1000, 470.82, 4096\n")

    probe = setup.detect_gpus(run=run)
    assert probe.status == "ok" and probe.gpus[0].compute is None
    assert len(calls) == 2 and calls[0][-1] == "--format=csv,noheader,nounits"


def test_detect_reports_driver_failure(monkeypatch):
    monkeypatch.setattr(setup.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    message = "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver."
    probe = setup.detect_gpus(run=lambda command, **kwargs: done(returncode=9, stdout=message))
    assert probe.status == "error" and probe.detail == message


def test_detect_reports_timeout(monkeypatch):
    monkeypatch.setattr(setup.shutil, "which", lambda name: "/usr/bin/nvidia-smi")

    def run(command, **kwargs):
        raise subprocess.TimeoutExpired(command, 30)

    assert setup.detect_gpus(run=run).status == "error"


# -- plan selection ----------------------------------------------------------


def probe(*cards) -> object:
    return setup.GpuProbe("ok", tuple(cards))


def test_supported_gpu_uses_gpu_profile_in_project_venv(tmp_path):
    plan = setup.choose_plan(probe(gpu()), cpu=False, root=tmp_path)
    assert plan.profile == "gpu"
    assert plan.venv == tmp_path / ".venv"
    assert plan.requirements == tmp_path / "requirements-gpu.txt"
    assert plan.notes == []


def test_tested_turing_card_is_supported_but_low_memory_is_noted(tmp_path):
    card = setup.parse_nvidia_smi("NVIDIA T400, 580.65.06, 7.5, 2048")[0]
    plan = setup.choose_plan(probe(card), cpu=False, root=tmp_path)
    assert plan.uses_gpu and "2048 MiB" in plan.notes[0]


def test_cpu_flag_and_missing_gpu_use_software_profile(tmp_path):
    for plan in (
        setup.choose_plan(probe(gpu()), cpu=True, root=tmp_path),
        setup.choose_plan(setup.GpuProbe("none"), cpu=False, root=tmp_path),
    ):
        assert plan.profile == "software"
        assert plan.venv == tmp_path / ".venv-software"
        assert plan.requirements == tmp_path / "requirements-dev.txt"
        assert plan.notes


def test_old_architecture_falls_back_to_software_and_names_a_supported_card(tmp_path):
    cards = (gpu(name="GTX 1080", compute=(6, 1)), gpu(index=1, name="RTX 4070", compute=(8, 9)))
    plan = setup.choose_plan(probe(*cards), cpu=False, root=tmp_path)
    assert plan.profile == "software"
    assert "compute 6.1" in plan.notes[0]
    assert "CUDA_VISIBLE_DEVICES=1" in plan.notes[1]


def test_cuda_visible_devices_selects_the_card_cuda_calls_device_zero(tmp_path):
    cards = (gpu(name="GTX 1080", compute=(6, 1)), gpu(index=1, name="RTX 4070", compute=(8, 9)))
    plan = setup.choose_plan(probe(*cards), cpu=False, root=tmp_path, visible_devices="1")
    assert plan.uses_gpu and plan.gpu.name == "RTX 4070"


@pytest.mark.parametrize(
    ("probe_value", "visible", "message"),
    [
        (setup.GpuProbe("error", detail="driver gone"), None, "nvidia-smi failed (driver gone)"),
        (probe(gpu(driver="560.94")), None, "driver 580 or newer"),
        (probe(gpu(driver="unknown")), None, "driver 580 or newer"),
        (probe(gpu(compute=None)), None, "compute capability"),
        (probe(gpu()), "3", "CUDA_VISIBLE_DEVICES points at GPU 3"),
    ],
)
def test_unusable_gpu_states_fail_with_next_step(tmp_path, probe_value, visible, message):
    with pytest.raises(setup.SetupError, match="(--cpu|unset it)") as error:
        setup.choose_plan(probe_value, cpu=False, root=tmp_path, visible_devices=visible)
    assert message in str(error.value)


def test_host_check_requires_64_bit_python_312_on_locked_platforms():
    setup.check_host((3, 12), 64, "linux", "x86_64")
    setup.check_host((3, 12), 64, "win32", "AMD64")
    with pytest.raises(setup.SetupError, match="winget install -e --id Python.Python.3.12"):
        setup.check_host((3, 13), 64, "win32", "AMD64")
    with pytest.raises(setup.SetupError, match="32-bit"):
        setup.check_host((3, 12), 32, "linux", "x86_64")
    with pytest.raises(setup.SetupError, match="Windows x64 and Linux x86_64 only"):
        setup.check_host((3, 12), 64, "darwin", "arm64")


# -- helpers -----------------------------------------------------------------


def test_stamp_tracks_requirements_content(tmp_path):
    venv, requirements = tmp_path / ".venv", tmp_path / "requirements-dev.txt"
    venv.mkdir()
    requirements.write_text("numpy==2.5.5\n", encoding="utf-8")
    assert not setup.stamp_matches(venv, requirements)
    setup.write_stamp(venv, requirements)
    assert setup.stamp_matches(venv, requirements)
    requirements.write_text("numpy==2.5.6\n", encoding="utf-8")
    assert not setup.stamp_matches(venv, requirements)


def test_pending_installs_reads_pip_report():
    report = {"install": [{"metadata": {"name": "numpy", "version": "2.5.5"}}, "junk"]}
    assert setup.pending_installs(report) == ["numpy==2.5.5"]
    assert setup.pending_installs({"install": []}) == []
    assert setup.pending_installs({}) == []


def no_disk_limit(monkeypatch):
    monkeypatch.setattr(setup, "GPU_FREE_GB", 0.0)
    monkeypatch.setattr(setup, "SOFTWARE_FREE_GB", 0.0)


@pytest.fixture
def checkout(tmp_path):
    for name in ("requirements-dev.txt", "requirements-gpu.txt"):
        (tmp_path / name).write_text("numpy==2.5.5\n", encoding="utf-8")
    return tmp_path


class FakeRunner:
    """Answers the commands setup runs; creates the venv Python on ``-m venv``."""

    def __init__(self, *, pip_rc=0, pending=None, installed=False, project_root=None):
        self.commands: list[list[str]] = []
        self.pip_rc = pip_rc
        self.pending = pending
        self.installed = installed
        self.project_root = project_root

    def __call__(self, command, **kwargs):
        self.commands.append(command)
        if command[1:3] == ["-m", "venv"]:
            python = setup.venv_python(Path(command[3]))
            python.parent.mkdir(parents=True)
            python.write_text("", encoding="utf-8")
            return done()
        if command[1] == "-c":
            code = command[2]
            if "struct.calcsize" in code:
                return done("True\n")
            if "m.distributions()" in code:
                return done("12\n" if self.installed else "0\n")
            if "direct_url.json" in code:
                if self.project_root is None:
                    return done(returncode=1)
                url = self.project_root.resolve().as_uri()
                return done(json.dumps({"url": url, "dir_info": {"editable": True}}))
            return done()
        if "--dry-run" in command:
            if self.pending is None:
                return done(returncode=1)  # pip could not tell, for example offline
            report = Path(command[command.index("--report") + 1])
            install = [{"metadata": {"name": n, "version": "1"}} for n in self.pending or []]
            report.write_text(json.dumps({"install": install}), encoding="utf-8")
            return done()
        if command[1:4] == ["-m", "pip", "install"]:
            return done(returncode=self.pip_rc)
        return done()


def make(checkout, runner, *, profile="software", **options):
    probe_value = setup.GpuProbe("none") if profile == "software" else probe(gpu())
    plan = setup.choose_plan(probe_value, cpu=False, root=checkout)
    options.setdefault("fetch", offline_fetch)
    return setup.Setup(plan, root=checkout, run=runner, interactive=False, **options)


def offline_fetch(url, destination):
    raise OSError("no network in tests")


def test_dry_run_prints_plan_and_changes_nothing(checkout, capsys):
    runner = FakeRunner()
    assert make(checkout, runner, profile="gpu", dry_run=True).run() == 0
    output = capsys.readouterr().out
    assert runner.commands == []
    assert sorted(path.name for path in checkout.iterdir()) == [
        "requirements-dev.txt",
        "requirements-gpu.txt",
    ]
    assert "Would create .venv" in output
    assert "Would download the public Ultralytics yolo26n-pose.pt" in output
    assert "Dog tracking needs the custom 24-keypoint weights" in output


def test_software_setup_installs_lock_project_and_runs_check(checkout, capsys):
    runner = FakeRunner()
    assert make(checkout, runner, yes=True).run() == 0
    joined = [" ".join(command) for command in runner.commands]
    assert any("-r " + str(checkout / "requirements-dev.txt") in line for line in joined)
    assert any("--no-deps -e " + str(checkout) in line for line in joined)
    assert joined[-1].endswith("-m scripts.launcher check")
    assert not any("--dry-run" in line for line in joined)  # a new venv needs no diff
    assert setup.stamp_matches(checkout / ".venv-software", checkout / "requirements-dev.txt")
    assert "Run the tests" in capsys.readouterr().out


def test_rerun_skips_finished_package_step(checkout):
    make(checkout, FakeRunner(), yes=True).run()
    rerun = FakeRunner(installed=True, project_root=checkout)
    assert make(checkout, rerun, yes=True).run() == 0
    assert not any(command[1:4] == ["-m", "pip", "install"] for command in rerun.commands)
    assert not any(command[1:3] == ["-m", "venv"] for command in rerun.commands)


def test_pip_failure_stops_with_next_step(checkout):
    with pytest.raises(setup.SetupError, match="pip could not install requirements-dev.txt"):
        make(checkout, FakeRunner(pip_rc=1), yes=True).run()
    assert not setup.stamp_matches(checkout / ".venv-software", checkout / "requirements-dev.txt")


def test_existing_env_is_not_changed_without_consent(checkout):
    make(checkout, FakeRunner(), yes=True).run()
    (checkout / "requirements-dev.txt").write_text("numpy==2.5.6\n", encoding="utf-8")
    runner = FakeRunner(pending=["numpy==2.5.6"], installed=True)
    with pytest.raises(setup.SetupError, match="--yes"):
        make(checkout, runner).run()
    assert not any(
        command[1:4] == ["-m", "pip", "install"] and "--dry-run" not in command
        for command in runner.commands
    )


def test_existing_env_is_not_changed_when_pip_cannot_compare(checkout):
    make(checkout, FakeRunner(), yes=True).run()
    (checkout / "requirements-dev.txt").write_text("numpy==2.5.6\n", encoding="utf-8")
    with pytest.raises(setup.SetupError, match="left unchanged"):
        make(checkout, FakeRunner(pending=None, installed=True)).run()


def test_existing_env_is_updated_with_yes(checkout):
    make(checkout, FakeRunner(), yes=True).run()
    (checkout / "requirements-dev.txt").write_text("numpy==2.5.6\n", encoding="utf-8")
    runner = FakeRunner(pending=["numpy==2.5.6"], installed=True)
    assert make(checkout, runner, yes=True).run() == 0
    assert any("-r" in command and "--dry-run" not in command for command in runner.commands)


def test_broken_existing_env_is_left_for_the_user(checkout):
    python = setup.venv_python(checkout / ".venv-software")
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")

    def run(command, **kwargs):
        return done("False\n")

    with pytest.raises(setup.SetupError, match="Rename or delete .venv-software"):
        make(checkout, run).run()


def test_gpu_failure_after_install_names_driver(checkout):
    runner = FakeRunner()
    original = runner.__call__

    def run(command, **kwargs):
        if command[1] == "-c" and "import torch,tensorrt" in command[2]:
            return done(returncode=1, stderr="AssertionError: torch.cuda.is_available() is False")
        return original(command, **kwargs)

    with pytest.raises(setup.SetupError, match="driver to 580 or newer"):
        make(checkout, run, profile="gpu", yes=True).run()


def test_main_turns_errors_into_one_line_and_exit_code(monkeypatch, capsys):
    monkeypatch.setattr(setup, "check_host", lambda: None)
    monkeypatch.setattr(setup, "detect_gpus", lambda: setup.GpuProbe("error", detail="boom"))
    assert setup.main([]) == 1
    error = capsys.readouterr().err.strip()
    assert error.startswith("Setup failed: nvidia-smi failed (boom).")
    assert "\n" not in error


# -- wrapper files -----------------------------------------------------------


def test_windows_wrappers_keep_crlf_and_shell_wrapper_keeps_lf():
    for name in ("setup.ps1", "setup.bat"):
        data = (ROOT / name).read_bytes()
        assert data.count(b"\n") == data.count(b"\r\n"), name
    assert b"\r\n" not in (ROOT / "setup.sh").read_bytes()


def test_wrappers_run_the_setup_module():
    for name in ("setup.ps1", "setup.sh"):
        assert "-m scripts.setup" in (ROOT / name).read_text(encoding="utf-8")
    assert "setup.ps1" in (ROOT / "setup.bat").read_text(encoding="utf-8")


def test_low_disk_space_stops_before_creating_env(checkout, monkeypatch):
    monkeypatch.setattr(setup, "SOFTWARE_FREE_GB", 1e9)
    runner = FakeRunner()
    with pytest.raises(setup.SetupError, match="Free some space"):
        make(checkout, runner, yes=True).run()
    assert runner.commands == []


def _scrcpy_zip(path, names):
    import zipfile

    with zipfile.ZipFile(path, "w") as bundle:
        for name in names:
            bundle.writestr(name, b"x")
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_scrcpy_bundle_is_checked_and_unpacked(checkout, monkeypatch):
    source = checkout / "bundle.zip"
    names = [f"{setup.SCRCPY_NAME}/scrcpy-server", f"{setup.SCRCPY_NAME}/adb.exe"]
    monkeypatch.setattr(setup, "SCRCPY_SHA256", _scrcpy_zip(source, names))

    def fetch(url, destination):
        assert url == setup.SCRCPY_URL
        destination.write_bytes(source.read_bytes())

    runner = FakeRunner()
    app = make(checkout, runner, fetch=fetch)
    app.ensure_scrcpy()
    target = checkout / setup.TOOLS_DIR / setup.SCRCPY_NAME
    assert (target / "adb.exe").is_file() and (target / "scrcpy-server").is_file()
    assert not list((checkout / setup.TOOLS_DIR).glob("*.part"))
    app.ensure_scrcpy()  # already there: nothing to do
    assert runner.commands == []


def test_scrcpy_bundle_with_wrong_hash_or_paths_is_refused(checkout, monkeypatch):
    archive = checkout / "bad.zip"
    _scrcpy_zip(archive, [f"{setup.SCRCPY_NAME}/adb.exe"])
    with pytest.raises(ValueError, match="SHA-256"):
        setup.install_scrcpy_archive(archive, checkout / "tools")
    digest = _scrcpy_zip(archive, [f"{setup.SCRCPY_NAME}/../evil.txt"])
    monkeypatch.setattr(setup, "SCRCPY_SHA256", digest)
    with pytest.raises(ValueError, match="unexpected path"):
        setup.install_scrcpy_archive(archive, checkout / "tools")
    assert not (checkout / "evil.txt").exists()


def test_failed_scrcpy_download_leaves_a_note_and_no_partial_file(checkout):
    app = make(checkout, FakeRunner())
    app.ensure_scrcpy()
    assert any("scrcpy" in note for note in app.plan.notes)
    assert not list((checkout / setup.TOOLS_DIR).glob("*.part"))


def test_platformio_is_installed_into_the_tools_folder_when_missing(checkout, monkeypatch):
    import scripts.launcher as launcher

    monkeypatch.setattr(launcher.shutil, "which", lambda name: None)
    monkeypatch.setattr(launcher.Path, "home", lambda: checkout / "home")
    runner = FakeRunner()
    make(checkout, runner, profile="gpu").ensure_platformio()
    assert any(setup.PLATFORMIO_SPEC in command for command in runner.commands)
