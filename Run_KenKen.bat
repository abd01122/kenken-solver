@echo off
title KenKen Solver
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    py main.py
) else (
    python main.py
)

if errorlevel 1 (
    echo.
    echo The KenKen GUI failed to start. Read the error above.
    pause
)
