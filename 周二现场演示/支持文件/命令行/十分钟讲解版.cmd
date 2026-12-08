@echo off
setlocal
chcp 65001 >nul
call "%~dp000 一键开始.cmd" --timed %*
set "DEMO_EXIT=%errorlevel%"
if not "%DEMO_EXIT%"=="0" if "%~1"=="" pause
exit /b %DEMO_EXIT%
