@echo off
setlocal
pushd "%~dp0rust" || exit /b 1
set "sp=%~dp0.venv\Lib\site-packages"
set "ort=%CD%\target\ort-cu13"
set "PATH=%ort%;%sp%\tensorrt_libs;%sp%\torch\lib;%PATH%"
set "exe=target\release\taff-tracker.exe"
set "model=..\models\yolo26n-person-17pose.onnx"
set "args=latency-test --source webcam --output none --frames 660 --warmup 60 --max-frame-age-ms 120"
if "%~1"=="" goto start
if /i "%~1"=="camera" goto start
if /i "%~1"=="camera720" (
    set "args=%args% --capture-width 1280 --capture-height 720"
    goto start
)
if /i "%~1"=="offline" (
    set "args=latency-test --source synthetic --fps 60 --output none --frames 240 --warmup 60"
    goto start
)
if /i "%~1"=="wireless" (
    set "args=run --source webcam --output udp --max-frame-age-ms 120"
    goto start
)
echo Usage: rust-test.bat [camera^|camera720^|offline^|wireless]
echo camera720 requests 1280x720 and stops if the camera delivers another size.
echo Only wireless sends gimbal commands. Press Ctrl+C to stop.
popd
exit /b 2

:start
if not exist "%exe%" (
    echo Build the Rust release with --features onnx,webcam first.
    goto failed
)
if not exist "%ort%\onnxruntime.dll" (
    echo Missing CUDA 13 ONNX Runtime DLLs in rust\target\ort-cu13.
    goto failed
)
if not exist "%model%" (
    echo Missing %model%.
    goto failed
)
if not exist "..\config.yaml" (
    echo Missing config.yaml.
    goto failed
)
"%exe%" %args% --config ..\config.yaml --detector onnx --model "%model%" --ort-dylib "%ort%\onnxruntime.dll" --provider tensorrt
set "rc=%errorlevel%"
popd
exit /b %rc%

:failed
popd
exit /b 1
