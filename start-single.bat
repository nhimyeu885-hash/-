@echo off
setlocal
cd /d "%~dp0"
echo Starting memo-main single service...
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start-single.ps1" %*
if errorlevel 1 (
  echo.
  echo Startup failed. Please screenshot the error above.
  echo.
  echo Manual fallback:
  echo   1^) cd /d "%~dp0"
  echo   2^) python -m uvicorn web_app_multimodal:app --host 0.0.0.0 --port 8000
  echo   3^) open http://localhost:8000 and http://localhost:8000/admin
  pause
)
endlocal
