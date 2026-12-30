@echo off
nasm -f win64 at1.asm -o at1.obj
if errorlevel 1 pause & exit /b 1

gcc at1.obj -o at1.exe
if errorlevel 1 pause & exit /b 1

at1.exe
pause