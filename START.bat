@echo off
setlocal
title eFootball Playing Trial
cd /d "%~dp0"
echo.
echo   eFOOTBALL PLAYING TRIAL
echo   -----------------------
if exist ".venv\Scripts\python.exe" goto check

echo   First run on this computer: preparing Python. This happens once.
where py >nul 2>nul
if errorlevel 1 (
  echo   [PROBLEM] Python is not installed. Get it from https://www.python.org/downloads/ and try again.
  goto failed
)
py -3 -m venv .venv
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 (
  echo   [PROBLEM] The Python parts could not be downloaded. Check the internet connection.
  goto failed
)

:check
".venv\Scripts\python.exe" "AUTOMATION\connection_manager\preflight.py"
if errorlevel 1 goto failed
echo.
echo   Opening the dashboard...
start "" ".venv\Scripts\pythonw.exe" "DASHBOARD\dashboard.py"
if "%EFPT_NO_PAUSE%"=="" timeout /t 3 >nul
exit /b 0

:failed
echo.
echo   The project did not start. Read the message above.
if "%EFPT_NO_PAUSE%"=="" pause
exit /b 1