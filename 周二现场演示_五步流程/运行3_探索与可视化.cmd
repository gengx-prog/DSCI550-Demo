@echo off
rem Stage 3 of 5: exploration / visualization.
rem Runs 3_exploration_visualization.py with the Python that ships in support/runtime. Double-click this file.
title DSCI 550 - 3 of 5 - Exploration and visualization
set "DEMO_NO_PAUSE=1"
"%~dp0support\runtime\python.exe" -X utf8 -B "%~dp03_exploration_visualization.py" %*
if errorlevel 1 pause
