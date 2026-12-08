@echo off
rem Stage 4 of 5: analysis / machine learning.
rem Runs 4_analysis_machine_learning.py with the Python that ships in support/runtime. Double-click this file.
title DSCI 550 - 4 of 5 - Analysis and machine learning
set "DEMO_NO_PAUSE=1"
"%~dp0support\runtime\python.exe" -X utf8 -B "%~dp04_analysis_machine_learning.py" %*
if errorlevel 1 pause
