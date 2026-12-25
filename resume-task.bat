@echo off
rem YB: go on with the task that was worked on last (after an interruption, a repaired problem, or answers).
rem For another task:  resume-task.bat TASK-ID
setlocal
chcp 65001 >nul
if "%~1"=="" (call "%~dp0pipeline\yb.cmd" run --resume) else (call "%~dp0pipeline\yb.cmd" run --resume --task "%~1")
set CODE=%ERRORLEVEL%
if "%CODE%"=="3" goto page
if "%CODE%"=="4" goto page
pause
exit /b %CODE%
:page
call "%~dp0review-task.bat" %1
exit /b %CODE%
