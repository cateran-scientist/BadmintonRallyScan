@echo off
chcp 65001 >nul
cd /d "%~dp0"

rem Port 8766 in use means a previous instance of the server is still running.
rem Kill the process holding the port first, otherwise the new instance cannot bind.
for /f "tokens=5" %%p in ('netstat -ano ^| findstr /R /C:":8766 .*LISTENING"') do (
  echo Port 8766 is used by PID %%p, terminating it...
  taskkill /PID %%p /F >nul 2>nul
)
rem Wait for the port to be released
ping -n 2 127.0.0.1 >nul

if exist "%~dp0venv\Scripts\python.exe" (
  "%~dp0venv\Scripts\python.exe" "%~dp0app_server.py"
) else (
  python "%~dp0app_server.py"
)
pause
