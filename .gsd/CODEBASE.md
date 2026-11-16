# Codebase Map

Generated: 2026-05-21T11:34:59Z | Files: 166 | Described: 0/166
<!-- gsd:codebase-meta {"generatedAt":"2026-05-21T11:34:59Z","fingerprint":"cd4f545c5c49e57de6b9a8b02f388b293e647adf","fileCount":166,"truncated":false} -->

### (root)/
- `.editorconfig`
- `.env.example`
- `.gitattributes`
- `.gitignore`
- `.pre-commit-config.yaml`
- `.python-version`
- `AGENTS.md`
- `config.yaml`
- `CONTRIBUTING.md`
- `launch.bat`
- `LICENSE`
- `pyproject.toml`
- `README.md`
- `requirements-dev.txt`
- `requirements.txt`
- `SECURITY.md`

### .github/workflows/
- `.github/workflows/lint.yml`
- `.github/workflows/tests.yml`

### calibration_data/
- `calibration_data/.gitkeep`

### docs/
- `docs/ARCHITECTURE.md`
- `docs/INSTALL.md`
- `docs/TUNING.md`

### engines/
- `engines/.gitkeep`

### firmware/esp32s3_gimbal/
- `firmware/esp32s3_gimbal/CMakeLists.txt`
- `firmware/esp32s3_gimbal/load_secrets.py`
- `firmware/esp32s3_gimbal/platformio.ini`
- `firmware/esp32s3_gimbal/sdkconfig.defaults`
- `firmware/esp32s3_gimbal/sdkconfig.esp32s3`
- `firmware/esp32s3_gimbal/wifi_secrets.env.example`

### firmware/esp32s3_gimbal/boards/
- `firmware/esp32s3_gimbal/boards/esp32-s3-devkitc-1-n16r8.json`

### firmware/esp32s3_gimbal/include/
- `firmware/esp32s3_gimbal/include/comm_task.h`
- `firmware/esp32s3_gimbal/include/config.h`
- `firmware/esp32s3_gimbal/include/control_task.h`
- `firmware/esp32s3_gimbal/include/servo_driver.h`

### firmware/esp32s3_gimbal/src/
- `firmware/esp32s3_gimbal/src/CMakeLists.txt`
- `firmware/esp32s3_gimbal/src/comm_task.c`
- `firmware/esp32s3_gimbal/src/control_task.c`
- `firmware/esp32s3_gimbal/src/idf_component.yml`
- `firmware/esp32s3_gimbal/src/main.c`
- `firmware/esp32s3_gimbal/src/servo_driver.c`

### logs/
- `logs/.gitkeep`

### models/
- `models/.gitkeep`

### scripts/
- `scripts/analyze_velocity_smoother.py`
- `scripts/benchmark_pipeline.py`
- `scripts/benchmark_preprocess.py`
- `scripts/calibrate.py`
- `scripts/ci.sh`
- `scripts/export_engines.py`
- `scripts/laser_capture.py`
- `scripts/laser_debug.py`
- `scripts/nudge_offset.py`

### src/
- `src/__init__.py`
- `src/cli.py`
- `src/config_loader.py`
- `src/config.py`
- `src/main.py`
- `src/process_supervisor.py`

### src/calibration/
- `src/calibration/__init__.py`
- `src/calibration/camera_model.py`
- `src/calibration/laser_boresight.py`
- `src/calibration/laser_calibrator.py`

### src/capture/
- `src/capture/__init__.py`
- `src/capture/preflight.py`
- `src/capture/process.py`

### src/inference/
- `src/inference/__init__.py`
- `src/inference/bootstrap.py`
- `src/inference/gpu_preprocess.py`
- `src/inference/pipeline.py`
- `src/inference/postprocess.py`
- `src/inference/process.py`
- `src/inference/result_publisher.py`
- `src/inference/telemetry.py`
- `src/inference/trt_engine.py`

### src/inference/stages/
- `src/inference/stages/__init__.py`
- `src/inference/stages/centroid.py`
- `src/inference/stages/servo.py`
- `src/inference/stages/tracker.py`

### src/laser/
- `src/laser/__init__.py`
- `src/laser/detector.py`

### src/output/
- `src/output/__init__.py`
- `src/output/auto_comm.py`
- `src/output/auto_controller.py`
- `src/output/diagnostics.py`
- `src/output/manual_control.py`
- `src/output/manual_loop.py`
- `src/output/process.py`
- `src/output/sender_factory.py`
- `src/output/serial_comm.py`
- `src/output/telemetry.py`
- `src/output/udp_comm.py`
- `src/output/velocity_smoother.py`
- `src/output/visualizer.py`

### src/shared/
- `src/shared/__init__.py`
- `src/shared/display_buffer.py`
- `src/shared/pose_schema.py`
- `src/shared/preflight.py`
- `src/shared/profiler.py`
- `src/shared/protocol.py`
- `src/shared/ring_buffer.py`
- `src/shared/types.py`

### src/tracking/
- `src/tracking/__init__.py`
- `src/tracking/adaptive.py`
- `src/tracking/botsort.py`
- `src/tracking/bytetrack.py`
- `src/tracking/kalman.py`
- `src/tracking/one_euro.py`
- `src/tracking/reid.py`

### src/ui/
- `src/ui/__init__.py`
- `src/ui/hotkeys.py`
- `src/ui/manual_keyboard.py`
- `src/ui/overlays.py`

### tests/
- *(54 files: 54 .py)*

### videos/
- `videos/.gitkeep`
