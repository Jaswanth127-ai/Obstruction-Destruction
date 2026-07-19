@echo off
REM Activate obsenv (if present) and run the synthetic unit tests.
cd /d "%~dp0"

if exist "obsenv\Scripts\python.exe" (
  set "PY=obsenv\Scripts\python.exe"
) else (
  set "PY=python"
)

"%PY%" -m pytest tests\ -v
pause
