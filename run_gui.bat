@echo off
rem 번호판 최적 프레임 추출 GUI 실행
cd /d "%~dp0"
start "" ".venv\Scripts\pythonw.exe" platecap.pyw
