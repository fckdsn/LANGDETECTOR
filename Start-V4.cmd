@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PY=python"
if exist "%USERPROFILE%\Documents\LANGDETECTOR\.venv\Scripts\python.exe" set "PY=%USERPROFILE%\Documents\LANGDETECTOR\.venv\Scripts\python.exe"
if exist "..\LANGDETECTOR\.venv\Scripts\python.exe" set "PY=..\LANGDETECTOR\.venv\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if "%~1"=="" (
  "%PY%" -B main.py gui
) else (
  "%PY%" -B main.py %*
)
if errorlevel 1 (
  echo.
  echo Sprawdz instalacje Pythona i zaleznosci w README.md.
  pause
  exit /b 1
)
