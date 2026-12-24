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
if /i "%~1"=="phone-rtc" (
    set "phone_rtc_out=none"
    goto phone_rtc_setup
)
if /i "%~1"=="phone-rtc-wireless" (
    set "phone_rtc_out=udp"
    goto phone_rtc_setup
)
if /i "%~1"=="iphone" (
    set "phone_rtc_out=none"
    set "phone_rtc_web=1"
    goto phone_rtc_setup
)
if /i "%~1"=="iphone-wireless" (
    set "phone_rtc_out=udp"
    set "phone_rtc_web=1"
    goto phone_rtc_setup
)
echo Usage: rust-test.bat [camera^|camera720^|offline^|wireless^|phone-rtc^|phone-rtc-wireless^|iphone^|iphone-wireless]
echo camera720 requests 1280x720 and stops if the camera delivers another size.
echo phone-rtc uses Android TaffCam over WebRTC; iphone uses iPhone Safari WebRTC (port 9444).
echo Only wireless, phone-rtc-wireless and iphone-wireless send gimbal commands. Press Ctrl+C to stop.
popd
exit /b 2

:phone_rtc_setup
set "exe=target\release\taff-tracker-phone-rtc.exe"
set "gst=%LOCALAPPDATA%\Programs\gstreamer\1.0\msvc_x86_64"
if not exist "%gst%\bin\gstreamer-1.0-0.dll" (
    echo Missing GStreamer runtime in %gst%\bin.
    goto failed
)
set "GSTREAMER_1_0_ROOT_MSVC_X86_64=%gst%"
set "PATH=%gst%\bin;%PATH%"
set "lan="
for /f "usebackq delims=" %%L in (`powershell -NoProfile -Command "foreach ($c in Get-NetIPConfiguration) { if ($c.IPv4DefaultGateway -and $c.NetAdapter.Status -eq 'Up') { $ip = $c.IPv4Address[0]; Write-Output ($ip.IPAddress + '/' + $ip.PrefixLength); break } }"`) do set "lan=%%L"
if "%lan%"=="" (
    echo No active IPv4 LAN interface found.
    goto failed
)
set "store=%LOCALAPPDATA%\taff-tracker\phones.json"
set "web_url=%LOCALAPPDATA%\taff-tracker\iphone_url.txt"
if not defined phone_rtc_web goto phone_rtc_android
if exist "%web_url%" del /q "%web_url%" >nul 2>&1
if not defined TAFF_NO_QR_WINDOW (
    if exist "%~dp0.venv\Scripts\pythonw.exe" (
        start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0scripts\show_iphone_qr.py" "%web_url%"
    )
)
set "args=run --source phone-rtc --phone-rtc-lan %lan% --phone-rtc-port 9444 --phone-rtc-store "%store%" --phone-rtc-web --phone-rtc-web-url-out "%web_url%" --output %phone_rtc_out% %~2 %~3 %~4 %~5 %~6 %~7 %~8 %~9"
goto start

:phone_rtc_android
set "args=run --source phone-rtc --phone-rtc-lan %lan% --phone-rtc-store "%store%" --output %phone_rtc_out% %~2 %~3 %~4 %~5 %~6 %~7 %~8 %~9"
goto start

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
