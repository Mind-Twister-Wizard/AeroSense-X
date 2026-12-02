@echo off
setlocal
cd /d "%~dp0"
set "PROFILE=final"
if not "%~1"=="" set "PROFILE=%~1"
if not exist ".venv\Scripts\python.exe" (
  where py >nul 2>nul
  if errorlevel 1 (
    python -m venv .venv || goto failed
  ) else (
    py -3.12 -m venv .venv || py -3.11 -m venv .venv || py -3.10 -m venv .venv || goto failed
  )
)
set "PY=.venv\Scripts\python.exe"
"%PY%" bootstrap.py || goto failed
if "%PROFILE%"=="verify" (
  "%PY%" -m unittest discover -s tests -v || goto failed
  echo Verification completed successfully.
  pause
  exit /b 0
)
"%PY%" -u run_v11.py --profile "%PROFILE%" || goto failed
if "%PROFILE%"=="smoke" (start "" "outputs\v11_smoke\report.html") else (start "" "outputs\v11_final\report.html")
echo Completed successfully.
pause
exit /b 0
:failed
echo AeroSense-X stopped. Read the error above. Re-run this launcher after resolving it; completed stages are cached.
pause
exit /b 1
