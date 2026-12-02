@echo off
rem dc4_rl viewer.
rem   Double-click: open every game log in runs\eval (choose a game from the list at the top).
rem   Drop log files (or a folder) onto this file: open just those.
setlocal
cd /d "%~dp0"
where py >nul 2>nul && (set "PY=py -3") || (set "PY=python")
if "%~1"=="" (
  %PY% scripts\view.py runs\eval
) else (
  %PY% scripts\view.py %*
)
if errorlevel 1 pause
