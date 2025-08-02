# GUI 阈值化功能修改说明

## 修改概述

根据用户要求，已将 `gui_main.py` 文件中左侧的实时摄像头画面替换为二进制（阈值化）实时视频画面，并添加了阈值控制功能。

## 主要修改内容

### 1. 变量初始化修改

在 `_init_variables()` 方法中添加了阈值化相关变量：

```python
# 阈值化相关
self.threshold_value = 64.0   # 初始阈值（与vision_core.py保持一致）
self.threshold_step = 0.5     # 每次调整的步长
self.show_binary = True       # 是否显示二进制画面
```

**说明：**
- 初始阈值设为 64.0，与 `vision_core.py` 中使用的固定阈值保持一致
- 步长设为 0.5，满足用户要求
- 添加了控制开关，便于后续扩展

### 2. UI界面修改

#### 2.1 摄像头显示区域修改 (`_create_camera_frame()`)

- **标题更改：** "摄像头实时显示" → "二进制阈值化实时显示"
- **添加阈值控制区域：**
  - 阈值显示标签：显示当前阈值数值
  - "+" 按钮：增加阈值（绿色背景）
  - "-" 按钮：减少阈值（红色背景）
  - 按钮尺寸：3x1，字体大小12，加粗

#### 2.2 控制按钮样式

```python
# 减少阈值按钮
self.threshold_minus_btn = tk.Button(
    button_frame, text="-", 
    font=('Arial', 12, 'bold'),
    bg=Config.COLORS['error'], fg='white',  # 红色背景
    width=3, height=1,
    command=self.decrease_threshold,
    relief=tk.RAISED, bd=2
)

# 增加阈值按钮  
self.threshold_plus_btn = tk.Button(
    button_frame, text="+", 
    font=('Arial', 12, 'bold'),
    bg=Config.COLORS['success'], fg='white',  # 绿色背景
    width=3, height=1,
    command=self.increase_threshold,
    relief=tk.RAISED, bd=2
)
```

### 3. 阈值控制功能实现

#### 3.1 阈值调整方法

```python
def increase_threshold(self):
    """增加阈值"""
    self.threshold_value = min(255.0, self.threshold_value + self.threshold_step)
    self.threshold_label.config(text=f"阈值: {self.threshold_value:.1f}")
    print(f"阈值增加到: {self.threshold_value:.1f}")

def decrease_threshold(self):
    """减少阈值"""
    self.threshold_value = max(0.0, self.threshold_value - self.threshold_step)
    self.threshold_label.config(text=f"阈值: {self.threshold_value:.1f}")
    print(f"阈值减少到: {self.threshold_value:.1f}")
```

**特点：**
- 阈值范围限制在 0-255 之间
- 每次调整步长为 0.5（符合用户要求）
- 实时更新显示标签
- 控制台输出调试信息

#### 3.2 阈值化处理方法

```python
def apply_threshold_to_frame(self, frame):
    """对帧应用阈值化处理（与vision_core.py保持一致的逻辑）"""
    if frame is None:
        return None
    
    # 转换为灰度图
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # 1. 先进行高斯模糊，减少噪声（与vision_core.py保持一致）
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # 2. 应用固定阈值（与vision_core.py保持一致）
    _, binary = cv2.threshold(blurred, self.threshold_value, 255, cv2.THRESH_BINARY)
    
    # 3. 转换回BGR格式以便显示
    binary_bgr = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    
    return binary_bgr
```

**重要特点：**
- **与 vision_core.py 保持一致：** 使用相同的高斯模糊预处理
- **固定阈值方法：** 使用 `cv2.THRESH_BINARY` 而非自适应阈值
- **实时可调：** 阈值值来自用户可调节的变量

### 4. 摄像头处理流程修改

#### 4.1 摄像头循环修改 (`_camera_loop()`)

```python
# 只在队列不满时处理显示帧，避免积压
if not self.frame_queue.full():
    display_frame = cv2.resize(frame, Config.CANVAS_SIZE)
    
    # 应用阈值化处理
    if self.show_binary:
        display_frame = self.apply_threshold_to_frame(display_frame)
    
    self.frame_queue.put(display_frame)
```

#### 4.2 显示更新修改 (`_update_camera_display()`)

```python
# 确保帧是BGR格式，然后转换为RGB
if len(latest_frame.shape) == 3:
    frame_rgb = cv2.cvtColor(latest_frame, cv2.COLOR_BGR2RGB)
else:
    # 如果是灰度图，转换为RGB
    frame_rgb = cv2.cvtColor(latest_frame, cv2.COLOR_GRAY2RGB)
```

**改进：**
- 添加了对灰度图的处理支持
- 确保二进制图像能正确显示

### 5. 测试文件

创建了 `test_threshold_gui.py` 测试文件，用于验证阈值化功能：
- 独立的简化GUI
- 渐变测试图像
- 实时阈值调节演示
- 不依赖摄像头硬件

## 技术要点

### 1. 阈值化算法一致性
- 与 `vision_core.py` 中第127行的实现保持一致
- 使用固定阈值而非自适应阈值
- 包含高斯模糊预处理步骤

### 2. 用户体验
- 实时响应阈值调整
- 直观的 +/- 按钮设计
- 清晰的数值显示
- 颜色编码（红色减少，绿色增加）

### 3. 代码结构
- 保持原有GUI布局和功能
- 模块化的阈值处理方法
- 易于扩展和维护

## 使用说明

1. 启动GUI后，左侧将显示二进制阈值化的实时视频
2. 使用 "+" 按钮增加阈值（步长0.5）
3. 使用 "-" 按钮减少阈值（步长0.5）
4. 阈值变化会实时应用到视频显示
5. 当前阈值数值会实时显示在按钮上方

## 兼容性

- 保留了所有原有的测量功能
- 不影响现有的并行测量逻辑
- 测量时仍使用原始彩色帧进行处理
- 仅显示部分使用二进制阈值化
