@echo off
rem YB: sets the tool up on this computer. Double-click. Can be started again at any time.
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PY="
call :find
if defined PY goto go
echo Python 3.12 is needed and was not found on this computer.
where winget >nul 2>nul
if errorlevel 1 goto manual
choice /c YN /m "Install Python 3.12 now (needs the internet)"
if errorlevel 2 goto manual
winget install --id Python.Python.3.12 --exact --source winget
call :find
if defined PY goto go
:manual
echo.
echo Please install "Python 3.12, Windows installer (64-bit)" from this page, then start setup.bat again:
echo   https://www.python.org/downloads/release/python-31210/
if not defined YB_NO_PAUSE pause
exit /b 1
:go
"%PY%" -I -B "%~dp0setup\setup.py"
set CODE=%ERRORLEVEL%
echo.
if not defined YB_NO_PAUSE pause
exit /b %CODE%

:find
for /f "delims=" %%P in ('py -3.12 -I -c "import sys; print(sys.executable)" 2^>nul') do set "PY=%%P"
if defined PY goto :eof
for %%P in ("%LocalAppData%\Programs\Python\Python312\python.exe" "%ProgramFiles%\Python312\python.exe") do if exist %%P set "PY=%%~P"
goto :eof
