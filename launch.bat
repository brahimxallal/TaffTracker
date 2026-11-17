@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "ROOT=%~dp0"
pushd "%ROOT%" >nul 2>&1
if errorlevel 1 (
    echo Cannot open the tracker checkout.
    exit /b 1
)
if /i "%~1"=="scrcpy" if "%~2"=="" goto scrcpy_direct

rem Keep the working GPU environment first. No installs or environment changes.
set "PYTHON="
if defined TAFF_PYTHON (
    set "PYTHON=%TAFF_PYTHON%"
    goto validate_python
)
if exist "%ROOT%.venv\Scripts\python.exe" (
    set "PYTHON=%ROOT%.venv\Scripts\python.exe"
    goto validate_python
)
if defined VIRTUAL_ENV if exist "%VIRTUAL_ENV%\Scripts\python.exe" (
    set "PYTHON=%VIRTUAL_ENV%\Scripts\python.exe"
    goto validate_python
)
if exist "%ROOT%.venv-software\Scripts\python.exe" (
    set "PYTHON=%ROOT%.venv-software\Scripts\python.exe"
    goto validate_python
)
for /f "delims=" %%P in ('py -3.12 -c "import sys;print(sys.executable)" 2^>nul') do (
    set "PYTHON=%%P"
    goto validate_python
)
for /f "delims=" %%P in ('where python.exe 2^>nul') do (
    "%%P" -c "import struct,sys;sys.exit(not(sys.version_info[:2]==(3,12) and struct.calcsize('P')==8))" >nul 2>&1
    if not errorlevel 1 (
        set "PYTHON=%%P"
        goto run_launcher
    )
)
echo Python 3.12 64-bit was not found. Create a project .venv or set TAFF_PYTHON to its python.exe.
set "LAUNCH_RC=1"
goto finish

:validate_python
"%PYTHON%" -c "import struct,sys;sys.exit(not(sys.version_info[:2]==(3,12) and struct.calcsize('P')==8))" >nul 2>&1
if errorlevel 1 (
    echo The selected Python must be a working Python 3.12 64-bit environment.
    echo Set TAFF_PYTHON to a compatible python.exe, or repair the project .venv.
    set "LAUNCH_RC=1"
    goto finish
)

:run_launcher
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
"%PYTHON%" -X utf8 -m scripts.launcher %*
set "LAUNCH_RC=%errorlevel%"
goto finish

rem Preserve the lightweight preview even on PCs without Python or CUDA.
:scrcpy_direct
set "SCRCPY_DIR=%ROOT%.codex_tools\scrcpy-win64-v5.0.1"
if exist "%SCRCPY_DIR%\scrcpy.exe" (
    set "PREVIEW_EXE=%SCRCPY_DIR%\scrcpy.exe"
    set "ADB=%SCRCPY_DIR%\adb.exe"
) else (
    where scrcpy.exe >nul 2>&1
    if errorlevel 1 (
        echo scrcpy was not found. Install scrcpy for Windows and retry.
        set "LAUNCH_RC=1"
        goto finish
    )
    set "PREVIEW_EXE=scrcpy.exe"
)
"%PREVIEW_EXE%" --select-tcpip --video-source=camera --camera-facing=back ^
    --camera-size=1280x720 --camera-fps=30 --video-codec=h264 --video-bit-rate=4M ^
    --video-buffer=0 --no-audio --no-control --print-fps --window-title="Wireless phone camera"
set "LAUNCH_RC=%errorlevel%"

:finish
popd
if "%LAUNCH_RC%"=="0" goto return
if "%LAUNCH_RC%"=="130" goto return
if "%~1"=="" pause
:return
endlocal & exit /b %LAUNCH_RC%
