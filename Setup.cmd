@echo off
rem Pelican setup: run this once (and again to change the game or settings).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup\setup.ps1" %*
if errorlevel 1 (
  echo.
  echo Setup did not finish. Read the message above, fix it and run Setup.cmd again.
)
echo.
pause
