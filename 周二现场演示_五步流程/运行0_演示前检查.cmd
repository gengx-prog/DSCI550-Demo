@echo off
rem Checks before the demo: runs programs 1 to 5 once, without their windows.
rem Runs 0_preflight.py with the Python that ships in support/runtime. Double-click this file.
title DSCI 550 - checks before the demo
set "DEMO_NO_PAUSE=1"
"%~dp0support\runtime\python.exe" -X utf8 -B "%~dp00_preflight.py" %*
rem The programs rename the window, so name it again. It stays open, so that the result can be read.
title DSCI 550 - checks before the demo
pause
