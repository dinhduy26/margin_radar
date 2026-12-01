@echo off
cd /d "%~dp0"
if not exist logs mkdir logs
if not exist .venv\Scripts\python.exe (
  echo [%date% %time%] Khong tim thay .venv\Scripts\python.exe >> logs\daily.log
  exit /b 1
)
".venv\Scripts\python.exe" -m src.run daily >> logs\daily.log 2>&1
