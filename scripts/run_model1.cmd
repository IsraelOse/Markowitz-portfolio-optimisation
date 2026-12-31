@echo off
rem Double-click to install the project and tune Model 1 on this PC.
rem It can be closed and started again. Finished forecasts are kept in data\model1.
cd /d "%~dp0.."
set OMP_NUM_THREADS=1
set PYTHONUNBUFFERED=1
set POETRY_VIRTUALENVS_IN_PROJECT=true
set "ERRORS=data\model1-errors.txt"
set "POETRY=poetry"
where poetry >nul 2>nul || set "POETRY=py -m poetry"
rem Poetry can itself be a batch file. Without "call", this window would close after it runs.
echo Checking packages
call %POETRY% install --only main --no-interaction
if errorlevel 1 goto failed
echo Starting Model 1
call ".venv\Scripts\python.exe" -m scripts.backtest_model1 2> "%ERRORS%"
if errorlevel 1 goto crashed
echo.
echo Finished. Results are in config\model1.json
pause
exit /b 0
:crashed
type "%ERRORS%"
:failed
echo.
echo Something went wrong. Please copy the message above.
pause
exit /b 1
