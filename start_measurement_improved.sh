#!/bin/bash

# 基于单目视觉的目标物测量装置启动脚本（改进版）
# 作者: NewC项目
# 日期: 2025-07-31

# 设置工作目录
cd /home/radxa/Desktop/NewC

# 激活Python虚拟环境
source ~/daily_env/bin/activate

# 设置显示环境变量 (用于GUI显示)
export DISPLAY=:0

# 等待系统完全启动和X服务器准备就绪
sleep 15

# 检查X服务器是否可用
echo "检查X服务器状态..."
while ! xset q &>/dev/null; do
    echo "等待X服务器启动..."
    sleep 2
done

# 检查摄像头设备并自动配置
echo "检查摄像头设备..."
CAMERA_FOUND=-1

for i in {0..3}; do
    if [ -e "/dev/video$i" ]; then
        echo "发现摄像头设备: /dev/video$i"
        # 测试摄像头是否可用
        if timeout 3 python3 -c "import cv2; cap=cv2.VideoCapture($i); print('Camera $i works:', cap.isOpened()); cap.release()" 2>/dev/null | grep -q "True"; then
            CAMERA_FOUND=$i
            echo "摄像头 /dev/video$i 可用"
            break
        fi
    fi
done

if [ $CAMERA_FOUND -eq -1 ]; then
    echo "警告: 未找到可用的摄像头设备"
    echo "$(date): 未找到可用摄像头" >> /var/log/measurement_device.log
else
    echo "使用摄像头: /dev/video$CAMERA_FOUND"
    # 临时修改配置文件中的摄像头索引
    sed -i "s/CAMERA_INDEX = [0-9]/CAMERA_INDEX = $CAMERA_FOUND/" main.py
fi

# 检查INA219传感器
echo "检查INA219传感器..."
python3 -c "
try:
    import smbus
    bus = smbus.SMBus(1)
    bus.read_byte(0x40)  # INA219默认地址
    print('INA219传感器检测成功')
except:
    print('INA219传感器未连接或地址错误')
" 2>/dev/null

# 启动GUI应用程序（捕获错误并重试）
echo "启动测量装置GUI..."
for attempt in {1..3}; do
    echo "尝试启动 GUI (第 $attempt 次)..."
    
    if python3 gui_main.py 2>&1; then
        echo "GUI 成功启动"
        break
    else
        echo "GUI 启动失败，等待 5 秒后重试..."
        echo "$(date): GUI启动失败 (尝试 $attempt)" >> /var/log/measurement_device.log
        sleep 5
    fi
    
    if [ $attempt -eq 3 ]; then
        echo "GUI 启动失败，已达到最大重试次数"
        echo "$(date): GUI启动失败，已达到最大重试次数" >> /var/log/measurement_device.log
    fi
done
