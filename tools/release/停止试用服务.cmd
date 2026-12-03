@echo off
setlocal
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"
"%~dp0python\python.exe" -B -m v3.tools.release.stop_trial
pause
