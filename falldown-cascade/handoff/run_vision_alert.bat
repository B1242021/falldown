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
echo  Vision part: fall detect -^> POST JSON alert
echo =====================================================
echo  1) Open ANOTHER terminal and run:  handoff\run_receiver.bat
echo  2) This window starts camera detect + webhook.
echo  Default webhook: http://127.0.0.1:8787/api/alarm
echo  Press Q in the video window to quit.
echo =====================================================
echo.

"%PY%" handoff\run_vision_alert.py --source 0 %*
endlocal
