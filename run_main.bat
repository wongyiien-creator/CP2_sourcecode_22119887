@echo off
setlocal
set LOGFILE=%1
if "%LOGFILE%"=="" set LOGFILE=output.log
cd /d "C:\Users\WCW\OneDrive\Documents\School\Y3_Sem2\CP2\CP2"
"C:\Users\WCW\anaconda3\python.exe" -u MainController.py > "%LOGFILE%" 2>&1
if errorlevel 1 (
  echo EXIT=1>> "%LOGFILE%"
) else (
  echo EXIT=0>> "%LOGFILE%"
)
