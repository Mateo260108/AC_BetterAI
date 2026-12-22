@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -m piloto %*
if "%~1"=="" pause
