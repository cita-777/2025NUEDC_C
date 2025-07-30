@echo off
echo 启动基于单目视觉的目标物测量装置GUI
echo ==========================================

REM 检查Python环境
python --version
if %errorlevel% neq 0 (
    echo 错误: Python未安装或未添加到PATH
    pause
    exit /b 1
)

REM 检查必要的库
echo 检查依赖库...
python -c "import cv2, numpy, tkinter, PIL" 2>nul
if %errorlevel% neq 0 (
    echo 警告: 部分依赖库可能未安装
    echo 正在尝试安装必要的库...
    pip install opencv-python numpy pillow pytesseract
)

REM 启动GUI程序
echo 启动GUI界面...
python gui_main.py

if %errorlevel% neq 0 (
    echo 程序运行出错
    pause
)
