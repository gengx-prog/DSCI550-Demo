@echo off
setlocal
set "PYTHONUTF8=1"
set "DEMO_PYTHON=%~dp0Numerai_Baseline_Q79_Run_Kit\Numerai_Run_Kit\.venv\Scripts\python.exe"
if exist "%DEMO_PYTHON%" goto run
echo Missing the project's CPU environment. Open PowerShell in Numerai_Run_Kit and run:
echo     py -3.13 setup_env.py run
set "DEMO_EXIT=1"
goto finish

:run
"%DEMO_PYTHON%" "%~dp0demo.py" %*
set "DEMO_EXIT=%errorlevel%"

:finish
if "%~1"=="" pause
exit /b %DEMO_EXIT%
