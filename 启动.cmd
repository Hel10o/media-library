@echo off
setlocal
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0launch_gui.ps1" %*
set "taskGuiExitCode=%errorlevel%"
if not "%taskGuiExitCode%"=="0" pause
exit /b %taskGuiExitCode%
