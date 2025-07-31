#!/bin/bash

# 基于单目视觉的目标物测量装置启动脚本（简化测试版）
# 作者: NewC项目
# 日期: 2025-07-31

# 记录启动时间
echo "$(date): 启动测量装置服务" >> /var/log/measurement_device.log

# 设置工作目录
cd /home/radxa/Desktop/NewC

# 激活Python虚拟环境（如果存在）
if [ -f ~/daily_env/bin/activate ]; then
    source ~/daily_env/bin/activate
    echo "$(date): 已激活虚拟环境" >> /var/log/measurement_device.log
else
    echo "$(date): 虚拟环境不存在，使用系统Python" >> /var/log/measurement_device.log
fi

# 设置显示环境变量
export DISPLAY=:0
export XAUTHORITY=/home/radxa/.Xauthority

# 等待系统完全启动
sleep 20

# 检查必要的Python包
echo "$(date): 检查Python依赖包..." >> /var/log/measurement_device.log
python3 -c "
import sys
required_packages = ['cv2', 'numpy', 'tkinter', 'PIL']
missing_packages = []

for package in required_packages:
    try:
        __import__(package)
        print(f'{package}: 已安装')
    except ImportError:
        missing_packages.append(package)
        print(f'{package}: 缺失')

if missing_packages:
    print(f'缺失的包: {missing_packages}')
    sys.exit(1)
else:
    print('所有依赖包都已安装')
" 2>&1 | tee -a /var/log/measurement_device.log

# 如果依赖检查失败，退出
if [ $? -ne 0 ]; then
    echo "$(date): Python依赖检查失败，退出" >> /var/log/measurement_device.log
    exit 1
fi

# 启动GUI应用程序
echo "$(date): 启动GUI应用程序..." >> /var/log/measurement_device.log
python3 gui_main.py 2>&1 | tee -a /var/log/measurement_device.log

echo "$(date): GUI应用程序已退出" >> /var/log/measurement_device.log
