@echo off
rem YB: start a new task. Drag a task ZIP onto this file, or put exactly one new ZIP into the folder "input" and double-click.
setlocal
chcp 65001 >nul
call "%~dp0pipeline\yb.cmd" run %1
set CODE=%ERRORLEVEL%
rem 3 = questions for you, 4 = stopped at something that must be repaired: the page says what to do
if "%CODE%"=="3" goto page
if "%CODE%"=="4" goto page
pause
exit /b %CODE%
:page
call "%~dp0pipeline\yb.cmd" run --review
exit /b %CODE%
