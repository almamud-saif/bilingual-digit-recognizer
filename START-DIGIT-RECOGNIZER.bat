@echo off
cd /d %~dp0
where py >nul 2>nul
if %errorlevel%==0 (
  py -3 backend\app.py --port 8767
) else (
  python backend\app.py --port 8767
)
pause
