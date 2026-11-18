@echo off
rem Set up pcoder on this Windows PC, then start it. Safe to run again.
python "%~dp0scripts\setup.py" %*
if errorlevel 9009 py -3 "%~dp0scripts\setup.py" %*
