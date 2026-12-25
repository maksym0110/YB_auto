@echo off
rem YB white-model pipeline. Usage: yb <command> [options]   (yb --help)
if not exist "%~dp0..\.venv\Scripts\python.exe" (
  echo The tool is not set up on this computer yet. Double-click setup.bat first.
  exit /b 1
)
"%~dp0..\.venv\Scripts\python.exe" "%~dp0yb.py" %*
