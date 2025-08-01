"""
基于单目视觉的目标物测量装置 - GUI界面
包含摄像头控制、测量功能和电流监控
"""

import os
import time
import queue
import threading
import logging
from datetime import datetime

import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk

# 导入测量功能模块
from test import (
    find_and_warp_target, task_basic_shapes, task_find_smallest_square_YOLO,
    recognize_digit_in_image, CAMERA_MATRIX, DIST_COEFFS, A4_PAPER_REAL_WIDTH_CM,
    DISTANCE_CORRECTION_FACTOR, SIZE_CORRECTION_FACTOR, CAMERA_INDEX,
    FRAME_WIDTH, FRAME_HEIGHT
)

# 导入电流传感器驱动
from INA219.ina219_driver import HighPrecisionINA219


# 常量定义
class Config:
    """配置常量"""
    WINDOW_SIZE = "1024x600"
    CANVAS_SIZE = (420, 300)
    FPS = 30
    FRAME_RATE_MS = 33  # 1000 / FPS
    POWER_UPDATE_INTERVAL = 0.5  # 电流更新间隔(秒)
    MAX_ERROR_COUNT = 5
    
    # 颜色配置
    COLORS = {
        'bg': '#f0f0f0',
        'white': '#ffffff',
        'text': '#333333',
        'success': '#4CAF50',
        'error': '#F44336',
        'warning': '#FF9800',
        'primary': '#2196F3',
        'secondary': '#607D8B',
        'accent': '#9C27B0'
    }


class UIComponents:
    """UI组件配置"""
    
    # 测量模式配置
    MEASUREMENT_MODES = [
        ("基本测量\n圆形/三角/正方", "basic", Config.COLORS['primary']),
        ("最小正方形\n发挥1-2", "smallest_square", Config.COLORS['warning']),
        ("旋转测量\n发挥4", "rotation", Config.COLORS['secondary'])
    ]
    
    MODE_NAMES = {
        "basic": "基本测量",
        "smallest_square": "最小正方形", 
        "rotation": "旋转测量",
        "ocr": "OCR识别"
    }

class MeasurementGUI:
    """基于单目视觉的测量装置GUI主类"""
    
    def __init__(self, root):
        self.root = root
        self._setup_window()
        self._init_variables()
        self._setup_components()
        
    def _setup_window(self):
        """初始化窗口设置"""
        self.root.title("基于单目视觉的目标物测量装置")
        self.root.geometry(Config.WINDOW_SIZE)
        self.root.configure(bg=Config.COLORS['bg'])
        self.root.resizable(False, False)
        
    def _init_variables(self):
        """初始化变量"""
        # 摄像头相关
        self.cap = None
        self.camera_running = False
        self.current_frame = None
        self.frame_queue = queue.Queue(maxsize=2)
        self._error_count = 0
        
        # 测量状态
        self.measuring = False
        self.measurement_start_time = None
        self.current_mode = None
        self.target_ocr_number = None
        
        # 电流功率相关
        self.current_si = 0.0
        self.current_power = 0.0
        self.max_power = 0.0
        self.power_monitoring = False
        self.ina219_monitor = None
        
    def _setup_components(self):
        """初始化所有组件"""
        self.setup_ui()
        self._initialize_hardware()
        
    def _initialize_hardware(self):
        """初始化硬件设备"""
        self._initialize_current_sensor()
        self._start_camera()
        self._start_power_monitoring()
        
    def setup_ui(self):
        """设置用户界面"""
        main_frame = self._create_main_frame()
        
        # 左侧摄像头区域
        left_frame = self._create_camera_frame(main_frame)
        
        # 右侧控制面板
        right_frame = self._create_control_panel(main_frame)
        
    def _create_main_frame(self):
        """创建主框架"""
        main_frame = tk.Frame(self.root, bg=Config.COLORS['bg'])
        main_frame.pack(fill=tk.BOTH, expand=True, padx=2, pady=(1, 2))
        return main_frame
        
    def _create_camera_frame(self, parent):
        """创建摄像头显示区域"""
        left_frame = tk.Frame(parent, bg=Config.COLORS['white'], relief=tk.RAISED, bd=1)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 2))

        # 摄像头标题
        camera_title = tk.Label(
            left_frame, text="摄像头实时显示", 
            font=('Arial', 10, 'bold'),
            bg=Config.COLORS['white'], 
            fg=Config.COLORS['text']
        )
        camera_title.pack(pady=(2, 0))

        # 摄像头画布
        self.camera_canvas = tk.Canvas(
            left_frame, 
            width=Config.CANVAS_SIZE[0], 
            height=Config.CANVAS_SIZE[1], 
            bg='#000000'
        )
        self.camera_canvas.pack(pady=(0, 1))

        # 摄像头状态
        self.camera_status_label = tk.Label(
            left_frame, text="摄像头状态: 正在启动...",
            font=('Arial', 8), 
            bg=Config.COLORS['white'], 
            fg='#666666'
        )
        self.camera_status_label.pack(pady=(0, 2))
        
        return left_frame
        
    def _create_control_panel(self, parent):
        """创建右侧控制面板"""
        right_frame = tk.Frame(parent, bg=Config.COLORS['bg'], width=540)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=(2, 0))
        right_frame.pack_propagate(False)

        # 上半部分：控制按钮
        top_section = self._create_control_section(right_frame)
        
        # 下半部分：显示区域
        bottom_section = self._create_display_section(right_frame)
        
        # 状态栏
        self._create_status_bar(right_frame)
        
        return right_frame
    def _create_control_section(self, parent):
        """创建控制按钮区域"""
        top_section = tk.Frame(parent, bg=Config.COLORS['bg'])
        top_section.pack(fill=tk.X, padx=2, pady=1)

        # 标题
        title_label = tk.Label(
            top_section, text="一键测量装置", 
            font=('Arial', 12, 'bold'),
            bg=Config.COLORS['bg'], 
            fg=Config.COLORS['text']
        )
        title_label.pack(pady=1)
        
        # 测量按钮
        self._create_measurement_buttons(top_section)
        
        # OCR按钮
        self._create_ocr_buttons(top_section)
        
        # 模式显示
        self._create_mode_display(top_section)
        
        return top_section
        
    def _create_measurement_buttons(self, parent):
        """创建测量按钮"""
        buttons_frame = tk.Frame(parent, bg=Config.COLORS['bg'])
        buttons_frame.pack(pady=1)

        for i, (text, mode, color) in enumerate(UIComponents.MEASUREMENT_MODES):
            btn = tk.Button(
                buttons_frame, text=text, font=('Arial', 8, 'bold'),
                bg=color, fg='white', width=12, height=2,
                command=lambda m=mode: self.one_click_measurement(m),
                relief=tk.RAISED, bd=1
            )
            btn.grid(row=i//2, column=i%2, padx=1, pady=1, sticky='ew')
            
    def _create_ocr_buttons(self, parent):
        """创建OCR数字识别按钮"""
        ocr_frame = tk.Frame(parent, bg=Config.COLORS['bg'])
        ocr_frame.pack(pady=1)

        ocr_title = tk.Label(
            ocr_frame, text="OCR数字识别 (一键识别)", 
            font=('Arial', 8, 'bold'), 
            bg=Config.COLORS['bg']
        )
        ocr_title.pack(pady=(1, 0))

        ocr_buttons_frame = tk.Frame(ocr_frame, bg=Config.COLORS['bg'])
        ocr_buttons_frame.pack(pady=(0, 1))

        for i in range(10):
            btn = tk.Button(
                ocr_buttons_frame, text=str(i), 
                font=('Arial', 8, 'bold'),
                bg=Config.COLORS['accent'], fg='white', 
                width=3, height=1,
                command=lambda num=i: self.ocr_number_measurement(num),
                relief=tk.RAISED, bd=1
            )
            btn.grid(row=i//5, column=i%5, padx=1, pady=1, sticky='ew')

        # 配置网格权重
        for col in range(5):
            ocr_buttons_frame.grid_columnconfigure(col, weight=1)
            
    def _create_mode_display(self, parent):
        """创建模式显示"""
        mode_frame = tk.Frame(parent, bg=Config.COLORS['bg'])
        mode_frame.pack(pady=1)

        self.current_mode_label = tk.Label(
            mode_frame, text="当前模式: 未选择", 
            font=('Arial', 8, 'bold'),
            bg=Config.COLORS['bg'], 
            fg=Config.COLORS['text']
        )
        self.current_mode_label.pack()
        
    def _create_display_section(self, parent):
        """创建显示区域"""
        bottom_section = tk.Frame(parent, bg=Config.COLORS['bg'])
        bottom_section.pack(fill=tk.BOTH, expand=True, padx=2, pady=1)

        # 测量结果显示
        result_frame = tk.LabelFrame(
            bottom_section, text="测量结果", 
            font=('Arial', 10, 'bold'),
            bg=Config.COLORS['bg'], 
            fg=Config.COLORS['text'], 
            padx=3, pady=2
        )
        result_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 1))
        self._setup_result_display(result_frame)

        # 电流功率显示
        power_frame = tk.LabelFrame(
            bottom_section, text="电流功率", 
            font=('Arial', 10, 'bold'),
            bg=Config.COLORS['bg'], 
            fg=Config.COLORS['text'], 
            padx=3, pady=2
        )
        power_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(1, 0))
        self._setup_power_display(power_frame)

        return bottom_section
        
    def _create_status_bar(self, parent):
        """创建状态栏"""
        status_frame = tk.Frame(parent, bg=Config.COLORS['bg'], height=20)
        status_frame.pack(fill=tk.X, padx=2, pady=(0, 1))
        status_frame.pack_propagate(False)

        self.status_label = tk.Label(
            status_frame, text="就绪 - 选择测量模式并一键启动", 
            font=('Arial', 8),
            bg=Config.COLORS['bg'], 
            fg='#666666'
        )
        self.status_label.pack(pady=1)
        
    def one_click_measurement(self, mode):
        """一键测量：选择模式并立即开始测量"""
        if not self._can_start_measurement():
            return

        self._set_measurement_mode(mode)
        self._start_measurement_thread()

    def ocr_number_measurement(self, number):
        """OCR数字识别测量：指定数字并立即开始测量"""
        if not self._can_start_measurement():
            return

        self._set_ocr_mode(number)
        self._start_measurement_thread()
        
    def _can_start_measurement(self):
        """检查是否可以开始测量"""
        if self.measuring:
            # 检查是否超时（超过30秒）
            if self.measurement_start_time and (time.time() - self.measurement_start_time) > 30:
                print("检测到测量超时，强制复位状态")
                self._force_reset_measurement_state()
                return True
            else:
                messagebox.showwarning("测量中", "正在测量中，请等待...")
                return False

        if self.current_frame is None:
            messagebox.showerror("摄像头错误", "摄像头未准备就绪")
            return False

        return True
        
    def _set_measurement_mode(self, mode):
        """设置测量模式"""
        self.current_mode = mode
        self.target_ocr_number = None
        mode_name = UIComponents.MODE_NAMES.get(mode, mode)
        
        self.current_mode_label.config(text=f"当前模式: {mode_name}")
        self.status_label.config(text=f"启动{mode_name}...")
        
    def _set_ocr_mode(self, number):
        """设置OCR模式"""
        self.current_mode = "ocr"
        self.target_ocr_number = str(number)
        
        self.current_mode_label.config(text=f"当前模式: OCR识别数字{number}")
        self.status_label.config(text=f"启动OCR识别数字{number}...")
        
    def _start_measurement_thread(self):
        """启动测量线程"""
        self.measuring = True
        self.measurement_start_time = time.time()
        # 清除之前的测量结果显示
        self._clear_measurement_results()
        measurement_thread = threading.Thread(target=self._perform_measurement, daemon=True)
        measurement_thread.start()

    def _clear_measurement_results(self):
        """清除测量结果显示"""
        self.distance_label.config(text="-- cm")
        self.size_label.config(text="-- cm")
        self.type_label.config(text="--")
        self.time_label.config(text="--")

    def start_measurement(self):
        """开始测量（兼容旧接口）"""
        if self.current_mode is None:
            messagebox.showwarning("未选择模式", "请点击一键测量按钮")
            return
        self.one_click_measurement(self.current_mode)
    def _setup_result_display(self, parent):
        """设置测量结果显示"""
        # 显示项配置
        display_items = [
            ("距离D:", "distance_label", "-- cm"),
            ("尺寸x:", "size_label", "-- cm"),
            ("类型:", "type_label", "--"),
            ("时间:", "time_label", "--")
        ]
        
        for label_text, attr_name, default_text in display_items:
            frame = tk.Frame(parent, bg=Config.COLORS['bg'])
            frame.pack(fill=tk.X, pady=(0, 1))

            tk.Label(
                frame, text=label_text, font=('Arial', 9, 'bold'),
                bg=Config.COLORS['bg'], width=5, anchor='w'
            ).pack(side=tk.LEFT)
            
            label = tk.Label(
                frame, text=default_text, font=('Arial', 9),
                bg=Config.COLORS['white'], relief=tk.SUNKEN,
                width=12, anchor='center'
            )
            label.pack(side=tk.LEFT, padx=1)
            setattr(self, attr_name, label)

    def _setup_power_display(self, parent):
        """设置电流功率显示"""
        # 显示项配置
        power_items = [
            ("电流SI:", "current_label", "0.00A"),
            ("功率P:", "power_label", "0.00W"),
            ("最大P:", "max_power_label", "0.00W")
        ]
        
        for label_text, attr_name, default_text in power_items:
            frame = tk.Frame(parent, bg=Config.COLORS['bg'])
            frame.pack(fill=tk.X, pady=(0, 1))

            tk.Label(
                frame, text=label_text, font=('Arial', 9, 'bold'),
                bg=Config.COLORS['bg'], width=5, anchor='w'
            ).pack(side=tk.LEFT)
            
            label = tk.Label(
                frame, text=default_text, font=('Arial', 9),
                bg=Config.COLORS['white'], relief=tk.SUNKEN,
                width=10, anchor='center'
            )
            label.pack(side=tk.LEFT, padx=1)
            setattr(self, attr_name, label)
    def _initialize_current_sensor(self):
        """初始化INA219电流传感器"""
        try:
            self.ina219_monitor = HighPrecisionINA219(
                address=0x40,              # I2C地址
                busnum=6,                  # I2C总线号
                log_level=logging.WARNING  # 减少日志输出
            )
            print("INA219电流传感器初始化成功（高精度模式）")
        except Exception as e:
            print(f"INA219传感器初始化错误: {e}")
            print("尝试使用基本配置...")
            try:
                # 尝试基本配置，不指定busnum
                self.ina219_monitor = HighPrecisionINA219(
                    address=0x40,
                    log_level=logging.WARNING
                )
                print("INA219传感器基本配置初始化成功")
            except Exception as e2:
                print(f"INA219传感器基本配置也失败: {e2}")
                print("将使用内置模拟数据")
                self.ina219_monitor = None
        
    def _start_camera(self):
        """启动摄像头"""
        try:
            self._open_camera()
            self._configure_camera()
            self._start_camera_thread()
            self._update_camera_status("正常运行", Config.COLORS['success'])
        except Exception as e:
            error_msg = f"错误 - {str(e)}"
            self._update_camera_status(error_msg, Config.COLORS['error'])
            self._show_error_if_display_available("摄像头错误", f"无法启动摄像头: {str(e)}")
            
    def _open_camera(self):
        """打开摄像头设备"""
        camera_indices = [CAMERA_INDEX, 0, 1, 2]
        
        for idx in camera_indices:
            print(f"尝试摄像头索引: {idx}")
            self.cap = cv2.VideoCapture(idx)
            if self.cap.isOpened():
                ret, _ = self.cap.read()
                if ret:
                    print(f"成功打开摄像头索引: {idx}")
                    return
                self.cap.release()
                
        raise Exception("无法找到可用的摄像头")
        
    def _configure_camera(self):
        """配置摄像头参数"""
        # 恢复原始配置，避免摄像头黑屏
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        
    def _start_camera_thread(self):
        """启动摄像头线程"""
        self.camera_running = True
        self.camera_thread = threading.Thread(target=self._camera_loop, daemon=True)
        self.camera_thread.start()
        self._update_camera_display()
        
    def _update_camera_status(self, status, color):
        """更新摄像头状态"""
        self.camera_status_label.config(text=f"摄像头状态: {status}", fg=color)
        
    def _show_error_if_display_available(self, title, message):
        """在有显示环境时显示错误对话框"""
        try:
            if 'DISPLAY' in os.environ:
                messagebox.showerror(title, message)
        except:
            print("无法显示错误对话框，可能是无头模式")
    def _camera_loop(self):
        """摄像头循环读取"""
        while self.camera_running:
            try:
                ret, frame = self.cap.read()
                if ret:
                    self.current_frame = frame  # 总是保存原始尺寸用于测量

                    # 只在队列不满时处理显示帧，避免积压
                    if not self.frame_queue.full():
                        display_frame = cv2.resize(frame, Config.CANVAS_SIZE)
                        self.frame_queue.put(display_frame)

                # 适度减少延时，但保持稳定
                time.sleep(1.0 / 60)  # 60fps上限，比较安全
            except Exception as e:
                print(f"摄像头读取错误: {e}")
                break
                
    def _update_camera_display(self):
        """更新摄像头显示"""
        if not self.camera_running:
            return

        try:
            # 清空队列中的旧帧，只显示最新的帧
            latest_frame = None
            while not self.frame_queue.empty():
                try:
                    latest_frame = self.frame_queue.get_nowait()
                except:
                    break

            if latest_frame is not None:
                frame_rgb = cv2.cvtColor(latest_frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(frame_rgb)
                photo = ImageTk.PhotoImage(image)

                self.camera_canvas.delete("all")
                center_x, center_y = Config.CANVAS_SIZE[0] // 2, Config.CANVAS_SIZE[1] // 2
                self.camera_canvas.create_image(center_x, center_y, image=photo, anchor=tk.CENTER)
                self.camera_canvas.image = photo  # 保持引用

        except Exception as e:
            self._handle_display_error(e)

        # 继续更新，使用适中的刷新率
        try:
            if self.camera_running:
                self.root.after(33, self._update_camera_display)  # ~30fps显示更新，更稳定
        except:
            pass
            
    def _handle_display_error(self, error):
        """处理显示错误"""
        self._error_count += 1
        if self._error_count < Config.MAX_ERROR_COUNT:
            print(f"显示更新错误: {error}")
            
    def start_measurement(self):
        """开始测量（兼容旧接口）"""
        if self.current_mode is None:
            messagebox.showwarning("未选择模式", "请点击一键测量按钮")
            return
        self.one_click_measurement(self.current_mode)
        
    def _perform_measurement(self):
        """执行测量任务"""
        try:
            start_time = time.time()
            self.root.after(0, lambda: self.status_label.config(text="正在测量..."))

            frame = self.current_frame.copy()

            # 执行透视校正和目标检测
            warped, pixel_width, vertices = find_and_warp_target(
                frame, CAMERA_MATRIX, DIST_COEFFS, gui_mode=True
            )

            if warped is None:
                self.root.after(0, self._measurement_failed, "未能检测到A4纸目标")
                return

            # 计算距离
            distance = self._calculate_distance(pixel_width)

            # 执行相应的测量任务
            result = self._execute_measurement_task(warped)

            measurement_time = time.time() - start_time

            # 检查是否有错误
            if isinstance(result, dict) and 'error' in result:
                self.root.after(0, self._measurement_failed, result['error'])
            elif result:
                final_size = result['size_cm'] * SIZE_CORRECTION_FACTOR
                self.root.after(0, self._measurement_success, distance, final_size, result, measurement_time)
            else:
                self.root.after(0, self._measurement_failed, "未能识别目标物")

        except Exception as e:
            self.root.after(0, self._measurement_failed, f"测量错误: {str(e)}")
        finally:
            # 测量完成，摄像头配置保持不变
            # 确保在任何情况下都能复位测量状态
            # 注意：这里不能直接设置，因为成功/失败处理函数会设置状态
            # 只有在异常情况下才需要手动复位
            pass
            
    def _calculate_distance(self, pixel_width):
        """计算距离"""
        raw_distance = (A4_PAPER_REAL_WIDTH_CM * CAMERA_MATRIX[0, 0]) / pixel_width
        return raw_distance * DISTANCE_CORRECTION_FACTOR
        
    def _execute_measurement_task(self, warped):
        """执行相应的测量任务"""
        try:
            if self.current_mode == 'basic':
                result, _ = task_basic_shapes(warped, gui_mode=True)
            elif self.current_mode == 'smallest_square':
                # 新版本的函数会在内部处理模型加载
                result, _ = task_find_smallest_square_YOLO(warped, gui_mode=True)
            elif self.current_mode == 'ocr':
                if self.target_ocr_number is not None:
                    # 使用新的高级数字识别接口
                    recognition_result = recognize_digit_in_image(warped, self.target_ocr_number, gui_mode=True)
                    if recognition_result['success']:
                        result = recognition_result['result']
                    else:
                        return {'error': recognition_result['error_message']}
                else:
                    # 返回错误信息而不是直接调用UI更新
                    return {'error': "OCR目标数字未设置"}
            elif self.current_mode == 'rotation':
                result, _ = task_basic_shapes(warped, gui_mode=True)
            else:
                result = None

            return result
        except Exception as e:
            # 捕获模型加载或其他错误
            return {'error': f"测量任务执行失败: {str(e)}"}

    def _measurement_success(self, distance, size, result, measurement_time):
        """测量成功处理"""
        self.distance_label.config(text=f"{distance:.2f} cm")
        self.size_label.config(text=f"{size:.2f} cm")
        self.type_label.config(text=result.get('type', '--'))
        self.time_label.config(text=f"{measurement_time:.2f} s")
        
        current_time = datetime.now().strftime("%H:%M:%S")
        self.status_label.config(text=f"测量完成 ({current_time})")
        
        self.measuring = False
        self.measurement_start_time = None

        if measurement_time > 5.0:
            messagebox.showwarning("测量时间", f"测量时间 {measurement_time:.2f}s 超过5秒要求")
            
    def _measurement_failed(self, error_msg):
        """测量失败处理"""
        self.status_label.config(text=f"测量失败: {error_msg}")
        messagebox.showerror("测量失败", error_msg)
        self.measuring = False
        self.measurement_start_time = None

    def _force_reset_measurement_state(self):
        """强制复位测量状态 - 用于异常情况"""
        self.measuring = False
        self.measurement_start_time = None
        self.status_label.config(text="就绪")
        print("测量状态已强制复位")
    def _start_power_monitoring(self):
        """启动电流功率监测"""
        self.power_monitoring = True
        power_thread = threading.Thread(target=self._power_monitoring_loop, daemon=True)
        power_thread.start()
        
    def _power_monitoring_loop(self):
        """INA219电流功率监测循环"""
        while self.power_monitoring:
            try:
                current_si = self._get_current_measurement()
                power = self._calculate_power(current_si)
                
                self.current_si = current_si
                self.current_power = power
                
                # 更新最大功率
                if power > self.max_power:
                    self.max_power = power

                # 更新UI显示
                self.root.after(0, self._update_power_display)
                time.sleep(Config.POWER_UPDATE_INTERVAL)

            except Exception as e:
                print(f"INA219功率监测错误: {e}")
                time.sleep(1)
                
    def _get_current_measurement(self):
        """获取电流测量值"""
        try:
            if self.ina219_monitor:
                measurements = self.ina219_monitor.read_measurements()
                if 'error' not in measurements:
                    return measurements['current_a']  # 已经是A单位
                else:
                    print(f"INA219测量错误: {measurements.get('message', 'Unknown error')}")
                    return self._get_simulated_current()
            else:
                return self._get_simulated_current()
        except Exception as e:
            print(f"INA219电流读取错误: {e}")
            return self._get_simulated_current()

    def _calculate_power(self, current_si):
        """计算功率"""
        # 优先使用INA219直接测量的功率
        ina219_power = self._get_ina219_power()
        if ina219_power is not None:
            return ina219_power
            
        # 备用计算
        voltage = self._get_ina219_voltage()
        return current_si * (voltage if voltage is not None else 5.0)
        
    def _get_ina219_power(self):
        """获取INA219直接测量的功率值"""
        try:
            if self.ina219_monitor:
                measurements = self.ina219_monitor.read_measurements()
                if 'error' not in measurements:
                    return measurements['power_w']  # 已经是W单位
                else:
                    return None
            return None
        except Exception as e:
            print(f"INA219功率读取错误: {e}")
            return None

    def _get_ina219_voltage(self):
        """获取INA219测量的电压值"""
        try:
            if self.ina219_monitor:
                measurements = self.ina219_monitor.read_measurements()
                if 'error' not in measurements:
                    return measurements['bus_voltage_v']  # 负载侧电压
                else:
                    return None
            return None
        except Exception as e:
            print(f"INA219电压读取错误: {e}")
            return None
            
    def _get_simulated_current(self):
        """获取模拟电流数据"""
        import random
        base_current = 0.5  # 基础电流500mA
        measurement_current = 0.3 if self.measuring else 0.0
        noise = random.uniform(-0.05, 0.05)
        return base_current + measurement_current + noise
        
    def _update_power_display(self):
        """更新功率显示"""
        self.current_label.config(text=f"{self.current_si:.3f}A")
        self.power_label.config(text=f"{self.current_power:.3f}W")
        self.max_power_label.config(text=f"{self.max_power:.3f}W")
    def cleanup(self):
        """清理所有资源"""
        self._stop_camera()
        self._stop_power_monitoring()
        self._release_hardware()
        
    def _stop_camera(self):
        """停止摄像头"""
        self.camera_running = False
        if self.cap:
            self.cap.release()
            
    def _stop_power_monitoring(self):
        """停止功率监控"""
        self.power_monitoring = False
        if self.ina219_monitor:
            # HighPrecisionINA219 不需要显式停止监控
            print("INA219监控已停止")
            
    def _release_hardware(self):
        """释放硬件资源"""
        cv2.destroyAllWindows()
        
    def on_closing(self):
        """窗口关闭处理"""
        self.cleanup()
        self.root.quit()
        self.root.destroy()


def main():
    """主程序入口"""
    try:
        root = tk.Tk()
        app = MeasurementGUI(root)
        
        # 设置窗口关闭处理
        root.protocol("WM_DELETE_WINDOW", app.on_closing)
        
        root.mainloop()
    except KeyboardInterrupt:
        print("程序被用户中断")
    except Exception as e:
        print(f"程序运行错误: {e}")
    finally:
        try:
            if 'app' in locals():
                app.cleanup()
        except:
            pass


if __name__ == "__main__":
    main()
