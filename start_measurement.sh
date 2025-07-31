#!/bin/bash

# 基于单目视觉的目标物测量装置启动脚本
# 作者: NewC项目
# 日期: 2025-07-31

# 记录启动时间
echo "$(date): 启动测量装置服务" >> /var/log/measurement_device.log

# 设置工作目录
cd /home/radxa/Desktop/NewC

# 激活Python虚拟环境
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
sleep 15

# 启动GUI应用程序
echo "$(date): 启动GUI应用程序..." >> /var/log/measurement_device.log
python3 gui_main.py 2>&1 | tee -a /var/log/measurement_device.log

echo "$(date): GUI应用程序已退出" >> /var/log/measurement_device.log
