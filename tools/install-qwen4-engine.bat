@echo off
rem StrataFork: download and install the Qwen4-35B-A3B engine by hand (see install-qwen4-engine.ps1).
rem Double-click, or: install-qwen4-engine.bat -InstallDir D:\software\Strata-fork
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install-qwen4-engine.ps1" %*
echo.
pause
