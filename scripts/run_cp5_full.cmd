@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_cp5_full.ps1" %*
set "rc=%errorlevel%"
if not "%rc%"=="0" echo CP5 stopped. Check outputs\cp5-full\logs and run again to resume.
pause
exit /b %rc%
