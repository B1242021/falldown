@echo off
setlocal
cd /d "%~dp0\.."

if exist ".venv\Scripts\python.exe" (
  set PY=.venv\Scripts\python.exe
) else (
  set PY=python
)

echo.
echo =====================================================
echo  Step 1: Demo receiver (terminal A)
echo =====================================================
echo  If port 8787 is already in use, close OLD receiver windows first.
echo  (Multiple receivers = POST goes to wrong window, A stays silent)
echo.

for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8787" ^| findstr "LISTENING"') do (
  echo  WARNING: port 8787 already used by PID %%a
  echo  Close that terminal or run: taskkill /PID %%a /F
  echo.
)

"%PY%" "handoff\demo_receiver.py" %*
endlocal
