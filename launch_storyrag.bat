@echo off
rem ============================================================
rem  StoryRAG 启动脚本
rem  用法: 双击本文件,或在命令行执行 launch_storyrag.bat
rem  额外参数会透传给 run_desktop.py(例如 --smoke-test)
rem ============================================================
chcp 65001 >nul
setlocal

set "PROJECT_ROOT=%~dp0"
if "%PROJECT_ROOT:~-1%"=="\" set "PROJECT_ROOT=%PROJECT_ROOT:~0,-1%"
set "PYTHON=%PROJECT_ROOT%\.venv\Scripts\python.exe"
set "ENTRY=%PROJECT_ROOT%\run_desktop.py"

if not exist "%PYTHON%" goto :no_venv
if not exist "%ENTRY%" goto :no_entry

cd /d "%PROJECT_ROOT%"
"%PYTHON%" "%ENTRY%" %*
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" goto :failed
endlocal & exit /b 0

:no_venv
echo.
echo [错误] 找不到项目虚拟环境:
echo   %PYTHON%
echo.
echo 请先在项目目录执行:
echo   python -m venv .venv
echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
echo.
pause
endlocal & exit /b 1

:no_entry
echo.
echo [错误] 找不到程序入口文件:
echo   %ENTRY%
echo.
pause
endlocal & exit /b 1

:failed
echo.
echo [错误] StoryRAG 异常退出,退出码 %EXIT_CODE%
echo 请把上面的错误信息截图反馈。
echo.
pause
endlocal & exit /b %EXIT_CODE%
