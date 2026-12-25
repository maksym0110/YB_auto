@echo off
rem YB: open the page of a task: progress, questions, furniture, repairs, official QC, files. For another task:  review-task.bat TASK-ID
setlocal
chcp 65001 >nul
if "%~1"=="" (call "%~dp0pipeline\yb.cmd" run --review) else (call "%~dp0pipeline\yb.cmd" run --review --task "%~1")
set CODE=%ERRORLEVEL%
if not "%CODE%"=="0" pause
exit /b %CODE%
