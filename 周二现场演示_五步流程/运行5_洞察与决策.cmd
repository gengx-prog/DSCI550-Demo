@echo off
rem Stage 5 of 5: insight / decisions.
rem Runs 5_insight_decisions.py with the Python that ships in support/runtime. Double-click this file.
title DSCI 550 - 5 of 5 - Insight and decisions
set "DEMO_NO_PAUSE=1"
"%~dp0support\runtime\python.exe" -X utf8 -B "%~dp05_insight_decisions.py" %*
if errorlevel 1 pause
