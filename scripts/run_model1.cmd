@echo off
rem Double-click to install the project and tune Model 1 on this PC.
rem It can be closed and started again. Finished forecasts are kept in data\model1.
cd /d "%~dp0.."
set OMP_NUM_THREADS=1
set "POETRY=poetry"
where poetry >nul 2>nul || set "POETRY=py -m poetry"
%POETRY% install --only main --no-interaction || goto :failed
%POETRY% run python -m scripts.backtest_model1 || goto :failed
echo.
echo Finished. Results are in config\model1.json
pause
exit /b 0
:failed
echo.
echo Something went wrong. Please copy the message above.
pause
exit /b 1
