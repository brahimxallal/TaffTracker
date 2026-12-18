@echo off
rem One-command setup for Windows: setup.bat [--cpu] [--dry-run] [--yes]
rem Runs setup.ps1 for this one run, even where PowerShell blocks scripts by default.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1" %*
exit /b %errorlevel%
