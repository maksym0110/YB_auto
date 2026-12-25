@echo off
rem Double-click this file, or drop a .blend, a shot folder or a ZIP on it
chcp 65001 >nul
set PY=python
where py >nul 2>nul && set PY=py -3
%PY% "%~dp0make_package.py" %*
pause
