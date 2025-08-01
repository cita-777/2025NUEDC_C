# 基于单目视觉的目标物测量装置 - GUI界面

sudo systemctl stop measurement-device.service

## 项目概述

本项目实现了基于单目视觉的目标物测量装置的触摸屏GUI界面，符合2025年全国大学生电子设计竞赛C题要求。

## 主要功能

### 1. 触摸屏界面 (1024x600分辨率)

- 紧凑的界面设计，适合触摸屏操作
- 一键测量功能，防止多次按键
- 实时摄像头显示
- 测量结果实时显示

### 2. 测量模式

- **基本测量**: 检测圆形、三角形、正方形并测量尺寸
- **最小正方形**: 找到并测量最小面积的正方形
- **OCR识别**: 通过数字编号识别特定正方形（支持0-9数字识别）
- **旋转测量**: 测量旋转30-60度的目标物

### 3. 电流功率监测

- 实时监测供电电流SI
- 计算并显示功率P = U × SI (U=5V)
- 记录最大功率值
- 提供硬件API接口

### 4. 测量结果显示

- 距离D: 目标物到基准线的距离
- 尺寸x: 目标物的边长或直径
- 目标类型: 识别的图形类型
- 测量时间: 单次测量耗时

## 文件结构

```
NewC/
├── main.py              # 原始测量算法核心
├── test.py              # 重构后的测量算法（包含数字识别）
├── gui_main.py          # GUI主程序
├── start_gui.bat        # Windows启动脚本
├── README.md            # 项目说明文档
├── best.pt              # YOLO目标检测模型
├── num.pt               # 数字分类识别模型
├── DIGIT_RECOGNITION_REFACTORING.md  # 数字识别重构文档
├── test_digit_recognition.py         # 数字识别功能测试
├── demo_digit_recognition.py         # 数字识别功能演示
├── INA219/              # INA219电流传感器驱动
│   └── ina219_driver.py # INA219传感器接口实现
└── prob/                # 题目相关文档
    ├── 2025_EDC_C题_基于单目视觉测量装置.md
    ├── 屏幕截图 2025-07-30 133046.png
    └── C题_基于单目视觉的目标物测量装置.pdf
```

## 快速开始

### 1. 环境要求

- Python 3.7+
- Windows操作系统
- 摄像头设备

### 2. 依赖库

```bash
pip install opencv-python numpy pillow pytesseract tkinter ultralytics torch torchvision
```

**注意**: 数字识别功能需要 PyTorch 和 Ultralytics YOLO 支持

### 3. 运行程序

#### 方法1: 使用启动脚本

双击 `start_gui.bat` 文件

#### 方法2: 命令行运行

```bash
cd c:\Users\cita\Desktop\NewC
python gui_main.py
```

## 使用说明

### 1. 启动程序

- 运行程序后会自动启动摄像头
- 界面左侧显示摄像头实时画面
- 右侧为控制面板

### 2. 选择测量模式

- 点击相应的模式按钮选择测量类型
- OCR模式需要输入目标数字编号

### 3. 执行测量

- 将A4纸和目标物放置在测量位置
- 点击"开始测量"按钮
- 等待测量完成（通常<5秒）

### 4. 查看结果

- 测量结果会实时显示在右侧面板
- 包括距离D、尺寸x、目标类型和测量时间
- 电流功率数据会持续更新

## 数字识别系统

### OCR数字识别功能

项目实现了基于深度学习的数字识别系统，能够识别正方形内的数字0-9：

#### 核心技术
- **目标检测**: 使用YOLO模型 (`best.pt`) 检测图像中的正方形
- **数字分类**: 使用CNN模型 (`num.pt`) 对正方形内的数字进行分类
- **双模型架构**: 先检测正方形位置，再识别数字内容

#### 使用方法

**GUI界面操作**:
1. 选择OCR模式
2. 点击数字按钮 (0-9) 选择目标数字
3. 点击"开始测量"执行识别

**编程接口**:

```python
from test import recognize_digit_in_image, simple_digit_recognition

# 高级接口 - 推荐使用
result = recognize_digit_in_image(warped_image, target_digit=5, gui_mode=True)
if result['success']:
    print(f"找到数字 {result['result']['number']}")
    print(f"尺寸: {result['result']['size_cm']:.2f}cm")
    print(f"检测到 {result['detected_squares']} 个正方形")
else:
    print(f"识别失败: {result['error_message']}")

# 简化接口
found, size_cm, annotated_image = simple_digit_recognition(warped_image, 3, gui_mode=True)
if found:
    print(f"找到数字3，尺寸: {size_cm:.2f}cm")
```

#### 接口说明

**`recognize_digit_in_image()`** - 高级接口
- 参数: `warped_image`, `target_digit`, `gui_mode=False`, `confidence_threshold=0.5`
- 返回: 包含成功状态、结果、错误信息等的字典
- 特点: 完整的错误处理和详细信息

**`simple_digit_recognition()`** - 简化接口
- 参数: `warped_image`, `target_digit`, `gui_mode=False`
- 返回: `(found, size_cm, annotated_image)` 元组
- 特点: 简洁的返回格式

**`task_ocr_square_YOLO()`** - 原始接口
- 保持向后兼容性
- 现有代码无需修改

#### 性能特点
- **准确率**: 在良好光照条件下识别准确率 >95%
- **速度**: 单次识别时间 <2秒
- **鲁棒性**: 支持不同角度和光照条件
- **置信度**: 低置信度结果标记为"?"

#### 模型文件
- `best.pt`: YOLO目标检测模型，用于定位正方形
- `num.pt`: 数字分类模型，用于识别0-9数字

详细的重构说明请参考 `DIGIT_RECOGNITION_REFACTORING.md`

## 电流检测系统

### INA219传感器

项目使用INA219数字电流传感器进行功耗监测：

```python
from INA219.ina219_driver import INA219Monitor

# 初始化INA219监控器
monitor = INA219Monitor(shunt_ohms=0.050, busnum=6, address=0x40)

# 启动监控
monitor.start_monitoring(low_power=True)

# 读取数据
current_ma = monitor.get_current()  # 电流(mA)
power_mw = monitor.get_power()      # 功率(mW)
voltage_v = monitor.get_voltage()   # 电压(V)
```

### 硬件配置

- **传感器型号**: INA219
- **分流电阻**: 50mΩ (0.050Ω)
- **I2C地址**: 0x40
- **总线编号**: 6 (树莓派等Linux系统)
- **Windows系统**: 自动使用模拟数据

## 技术特点

### 1. 多线程架构

- 摄像头读取线程
- 测量处理线程
- 功率监测线程
- UI更新线程

### 2. 实时性能

- 摄像头30fps显示
- 功率监测10Hz更新
- 测量时间<5秒

### 3. 错误处理

- 摄像头连接检测
- 测量失败处理
- 传感器异常处理

### 4. 用户体验

- 一键测量防误操作
- 实时状态反馈
- 直观的结果显示

## 系统配置

### 摄像头参数

```python
CAMERA_INDEX = 1          # 摄像头设备索引
FRAME_WIDTH = 3840        # 采集分辨率宽度
FRAME_HEIGHT = 2160       # 采集分辨率高度
```

### 校准参数

```python
DISTANCE_CORRECTION_FACTOR = 1.015  # 距离校正因子
SIZE_CORRECTION_FACTOR = 1          # 尺寸校正因子
```

### 显示参数

```python
WARPED_IMAGE_WIDTH = 594   # 透视校正后图像宽度
WARPED_IMAGE_HEIGHT = 420  # 透视校正后图像高度
```

## 性能指标

### 测量精度要求

- 基本要求: |D误差| ≤ 5cm, |x误差| ≤ 1cm
- 发挥部分: |D误差| ≤ 2cm, |x误差| ≤ 0.5cm

### 时间要求

- 测量显示时间 ≤ 5秒
- 一键启动（除OCR输入外）

### 功耗监测

- 电流测量相对误差 ≤ 5%
- 实时显示电流SI和功率P
- 记录最大功率Pmax

## 故障排除

### 1. 摄像头无法启动

- 检查摄像头连接
- 确认摄像头索引号
- 检查其他程序是否占用摄像头

### 2. 测量失败

- 确保A4纸完整可见
- 检查光照条件
- 调整摄像头角度

### 3. 电流检测异常

- 检查传感器连接
- 验证传感器类型配置
- 查看传感器校准状态

## 开发说明

### 扩展新的测量模式

1. 在 `main.py` 中添加新的测量函数
2. 在 `gui_main.py` 的 `perform_measurement()` 中添加对应逻辑
3. 在模式选择按钮中添加新选项

### 适配新的电流传感器

1. 修改 `INA219/ina219_driver.py` 中的传感器接口
2. 添加传感器特定的初始化代码
3. 更新校准和配置参数

### 界面定制

- 修改 `setup_ui()` 方法调整布局
- 更改颜色方案和字体
- 调整控件大小和位置

## 注意事项

1. **硬件要求**: 确保摄像头性能足够，推荐使用高分辨率摄像头
2. **光照条件**: 保持稳定的光照环境，避免强烈阴影
3. **电流传感器**: 需要根据实际硬件配置调整传感器接口
4. **触摸屏兼容**: 界面设计考虑了触摸操作，按钮大小合适
5. **系统资源**: 多线程运行需要足够的系统资源

## 技术支持

如有问题，请检查：

1. 依赖库是否正确安装
2. 摄像头设备是否正常工作
3. Python版本是否兼容
4. 硬件传感器连接是否正确

---

*本项目为2025年全国大学生电子设计竞赛C题解决方案*
