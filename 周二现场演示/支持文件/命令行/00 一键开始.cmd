@echo off
setlocal
chcp 65001 >nul
set "RUNTIME=%~dp0..\runtime\python.exe"
if exist "%RUNTIME%" goto start
echo 请确认整个「周二现场演示」文件夹已复制完整，缺少支持文件中的 Python 运行环境。
if "%~1"=="" pause
exit /b 1
:start
"%RUNTIME%" -X utf8 -B "%~dp0..\present.py" all %*
set "DEMO_EXIT=%errorlevel%"
if not "%DEMO_EXIT%"=="0" if "%~1"=="" pause
exit /b %DEMO_EXIT%
