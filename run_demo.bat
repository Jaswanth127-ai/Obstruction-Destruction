@echo off
REM Activate obsenv (if present) and run the live webcam demo.
cd /d "%~dp0"

if exist "obsenv\Scripts\python.exe" (
  set "PY=obsenv\Scripts\python.exe"
) else (
  set "PY=python"
)

REM Dog weights: last.pt in project root (custom YOLOv5).
"%PY%" src\main.py
pause
