@echo off
REM ============================================================================
REM KRA RaceIQ — Automated Daily Collector (Windows Task Scheduler)
REM Schedule this .bat file in Windows Task Scheduler (e.g., Fri/Sat/Sun 20:30 KST)
REM to automatically sync finished KRA races and retrain the ML ensemble.
REM ============================================================================

setlocal
cd /d "%~dp0.."

set PYTHON_EXE=%CD%\.venv\Scripts\python.exe
if not exist "%PYTHON_EXE%" (
    set PYTHON_EXE=python
)

echo [%DATE% %TIME%] Running KRA RaceIQ automated collector...
"%PYTHON_EXE%" collector\collect.py --days 7 --ping-render https://kra-raceiq.onrender.com

endlocal
