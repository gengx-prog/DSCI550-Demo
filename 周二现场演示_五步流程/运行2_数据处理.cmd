@echo off
rem Stage 2 of 5: data processing.
rem Runs 2_data_processing.py with the Python that ships in support/runtime. Double-click this file.
title DSCI 550 - 2 of 5 - Data processing
set "DEMO_NO_PAUSE=1"
"%~dp0support\runtime\python.exe" -X utf8 -B "%~dp02_data_processing.py" %*
if errorlevel 1 pause
