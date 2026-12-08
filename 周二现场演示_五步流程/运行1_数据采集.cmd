@echo off
rem Stage 1 of 5: data collection.
rem Runs 1_data_collection.py with the Python that ships in support/runtime. Double-click this file.
title DSCI 550 - 1 of 5 - Data collection
set "DEMO_NO_PAUSE=1"
"%~dp0support\runtime\python.exe" -X utf8 -B "%~dp01_data_collection.py" %*
if errorlevel 1 pause
