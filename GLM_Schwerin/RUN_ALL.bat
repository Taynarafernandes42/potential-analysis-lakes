@echo off
rem Double-click to run all steps (python run_all.py, 10-20 min).
rem Options in a terminal: python run_all.py --calibrate / --only 3a 4a / --from 3c
cd /d "%~dp0"
python run_all.py %*
echo.
pause
