@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv
    if errorlevel 1 goto error
)
".venv\Scripts\python.exe" -I tools\start_local.py
if errorlevel 1 goto error
".venv\Scripts\python.exe" -m autorerep --open
if errorlevel 1 goto error
exit /b 0

:error
echo AutoReRep did not start. Check the error above and docs/workbench.md.
pause
exit /b 1
