@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem 이 폴더 안의 .venv 에만 패키지를 설치합니다. 컴퓨터의 기존 Python 환경은 바꾸지 않습니다.
set PY=python
where py >nul 2>nul && set PY=py -3
%PY% --version
if errorlevel 1 (
  echo Python이 설치되어 있지 않습니다. README의 1단계를 먼저 해 주세요.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo 이 폴더 안에 전용 환경 .venv 를 만듭니다...
  %PY% -m venv .venv
  if errorlevel 1 (
    echo 전용 환경을 만들지 못했습니다. 이 창의 내용을 연구자에게 보내 주세요.
    pause
    exit /b 1
  )
)
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
  echo 설치 중 오류가 났습니다. 이 창의 내용을 연구자에게 보내 주세요.
) else (
  echo 설치가 끝났습니다. 이제 run.bat 을 더블클릭하세요.
)
pause
