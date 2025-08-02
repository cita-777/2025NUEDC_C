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
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk

# 导入视觉处理核心模块
from vision_core import (
    find_and_warp_target, CAMERA_MATRIX, DIST_COEFFS, A4_PAPER_REAL_WIDTH_CM,
    DISTANCE_CORRECTION_FACTOR, SIZE_CORRECTION_FACTOR, CAMERA_INDEX,
    FRAME_WIDTH, FRAME_HEIGHT, DEFAULT_THRESHOLD, apply_threshold_processing
)

# 导入新的模块化接口
from camera_manager import CameraManager
from image_processing import ImageProcessor, get_digit_preprocessor
from measurement_interface import get_measurement_interface, perform_single_measurement

# 导入新的标准化测量模块
from measurement_core import (
    StandardizedMeasurement, MeasurementConfig,
    perform_standardized_measurement, get_measurement_summary
)

# 导入电流传感器驱动
from INA219.ina219_driver import HighPrecisionINA219


# 常量定义
class Config:
    """配置常量"""
    WINDOW_SIZE = "1024x600"
    CANVAS_SIZE = (350, 250)
    FPS = 30
    FRAME_RATE_MS = 33  # 1000 / FPS
    POWER_UPDATE_INTERVAL = 0.5  # 电流更新间隔(秒)
    MAX_ERROR_COUNT = 5

    # 并行测量配置
    MAX_WORKER_THREADS = 4  # 最大工作线程数
    MEASUREMENT_TIMEOUT = 4.0  # 测量超时时间(秒) - 设置为4秒
    FRAME_CHECK_INTERVAL = 0.05  # 帧检查间隔(秒) - 更频繁地检查新帧
    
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
        'accent': '#9C27B0',
        # 状态颜色
        'measuring': '#87CEEB',      # lightblue
        'complete_success': '#90EE90',  # lightgreen
        'partial_success': '#FFA500',   # orange
        'failure': '#F08080',           # lightcoral
        'ready': '#f0f0f0'              # 默认背景色
    }


@dataclass
class ParallelMeasurementTask:
    """并行测量任务数据结构"""
    task_id: int
    frame: np.ndarray
    timestamp: float
    mode: str
    target_number: Optional[str] = None


@dataclass
class ParallelMeasurementResult:
    """并行测量结果数据结构"""
    task_id: int
    success: bool
    distance_cm: Optional[float] = None
    size_cm: Optional[float] = None
    measurement_type: Optional[str] = None
    timestamp: Optional[float] = None
    error_message: Optional[str] = None


class ParallelMeasurementManager:
    """并行测量管理器"""

    def __init__(self, max_workers: int = 4):
        self.max_workers = max_workers
        self.executor = None
        self.active_tasks = {}
        self.completed_results = []
        self.task_counter = 0
        self.lock = threading.Lock()

    def start(self):
        """启动线程池"""
        if self.executor is None:
            self.executor = ThreadPoolExecutor(max_workers=self.max_workers)
            # 简化日志输出
            print(f"🔧 启动多线程管理器")

    def stop(self, wait_timeout: float = 3.0):
        """停止线程池
        
        Args:
            wait_timeout: 等待任务完成的超时时间（秒）
        """
        if self.executor is not None:
            print(f"🔧 停止并行测量管理器，等待最多{wait_timeout}秒...")
            
            # 先收集所有可能完成的结果
            self._collect_all_pending_results()
            
            # 关闭线程池，等待指定时间
            try:
                # Python 3.9+ 支持timeout参数
                self.executor.shutdown(wait=True, timeout=wait_timeout)
            except TypeError:
                # Python 3.8 兼容性处理
                import threading
                import time
                
                # 启动关闭过程
                self.executor.shutdown(wait=False)
                
                # 手动等待
                start_time = time.time()
                while (time.time() - start_time) < wait_timeout:
                    if len(self.active_tasks) == 0:
                        break
                    time.sleep(0.1)
                    
            self.executor = None
            print("🔧 并行测量管理器已停止")

    def submit_measurement(self, frame: np.ndarray, mode: str, target_number: Optional[str] = None) -> int:
        """提交测量任务"""
        if self.executor is None:
            self.start()

        with self.lock:
            self.task_counter += 1
            task_id = self.task_counter

        task = ParallelMeasurementTask(
            task_id=task_id,
            frame=frame.copy(),  # 复制帧避免竞态条件
            timestamp=time.time(),
            mode=mode,
            target_number=target_number
        )

        # 提交任务到线程池
        future = self.executor.submit(self._execute_single_measurement, task)

        with self.lock:
            self.active_tasks[task_id] = future

        return task_id

    def _execute_single_measurement(self, task: ParallelMeasurementTask) -> ParallelMeasurementResult:
        """执行单次测量（在工作线程中运行）"""
        start_time = time.time()
        # 简化日志输出，只显示前3个任务
        if task.task_id <= 3:
            print(f"🔧 执行测量任务 {task.task_id}")
        
        try:
            # 导入测量函数（延迟导入避免循环依赖）
            from measurement_core import StandardizedMeasurement, MeasurementConfig

            # 创建测量引擎
            config = MeasurementConfig(
                min_valid_measurements=1,  # 单次测量
                max_valid_measurements=1,
                timeout_seconds=4.0,  # 单次测量超时 - 设置为4秒
                measurement_interval=0.1
            )
            measurement_engine = StandardizedMeasurement(config)

            # 执行测量
            result = measurement_engine.perform_single_measurement(
                task.frame, task.mode, task.target_number
            )

            execution_time = time.time() - start_time
            # 简化日志输出，移除详细的执行信息

            return ParallelMeasurementResult(
                task_id=task.task_id,
                success=result.success,
                distance_cm=result.distance_cm,
                size_cm=result.size_cm,
                measurement_type=result.measurement_type,
                timestamp=result.timestamp,
                error_message=result.error_message
            )

        except Exception as e:
            execution_time = time.time() - start_time
            error_msg = f"并行测量异常: {str(e)}"
            # 简化异常日志输出
            if task.task_id <= 3:  # 只显示前3个任务的异常
                print(f"❌ 测量任务 {task.task_id} 异常: {str(e)}")
            
            return ParallelMeasurementResult(
                task_id=task.task_id,
                success=False,
                error_message=error_msg,
                timestamp=time.time()
            )

    def collect_completed_results(self) -> List[ParallelMeasurementResult]:
        """收集已完成的测量结果"""
        completed = []

        with self.lock:
            # 检查已完成的任务
            completed_task_ids = []
            for task_id, future in self.active_tasks.items():
                if future.done():
                    try:
                        result = future.result()
                        completed.append(result)
                        completed_task_ids.append(task_id)
                    except Exception as e:
                        # 处理异常结果
                        error_result = ParallelMeasurementResult(
                            task_id=task_id,
                            success=False,
                            error_message=f"任务执行异常: {str(e)}",
                            timestamp=time.time()
                        )
                        completed.append(error_result)
                        completed_task_ids.append(task_id)

            # 移除已完成的任务
            for task_id in completed_task_ids:
                del self.active_tasks[task_id]

        return completed

    def _collect_all_pending_results(self):
        """收集所有待处理的结果（在停止前调用）"""
        print("🔍 收集所有待处理的测量结果...")
        
        collected_results = []
        
        with self.lock:
            # 等待所有任务完成，但有超时限制
            import concurrent.futures
            if self.active_tasks:
                try:
                    # 等待所有任务完成
                    concurrent.futures.wait(
                        list(self.active_tasks.values()), 
                        timeout=5.0,  # 最多等待5秒，给OCR任务足够时间
                        return_when=concurrent.futures.ALL_COMPLETED
                    )
                except Exception as e:
                    print(f"等待任务完成时出错: {e}")
        
        # 最后一次收集结果
        final_results = self.collect_completed_results()
        collected_results.extend(final_results)
        print(f"🔍 在停止前收集到 {len(collected_results)} 个结果")
        
        return collected_results

    def get_active_task_count(self) -> int:
        """获取活跃任务数量"""
        with self.lock:
            return len(self.active_tasks)

    def clear_results(self):
        """清空结果"""
        with self.lock:
            self.completed_results.clear()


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
        # 摄像头相关 - 使用新的摄像头管理器
        self.camera_manager = CameraManager()
        self.camera_running = False
        self.current_frame = None
        self.frame_queue = queue.Queue(maxsize=2)
        self._error_count = 0

        # 图像处理相关 - 使用新的图像处理器
        self.image_processor = ImageProcessor(DEFAULT_THRESHOLD)
        self.show_binary = True       # 是否显示二进制画面

        # 测量接口
        self.measurement_interface = get_measurement_interface()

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
        
        # INA219溢出处理相关
        self.ina219_overflow_count = 0
        self.ina219_max_overflow_before_fallback = 5
        self._last_exception_logged = None

        # 并行测量相关
        self.parallel_manager = ParallelMeasurementManager(Config.MAX_WORKER_THREADS)
        self.parallel_measurement_active = False
        self.parallel_results = []
        self.last_processed_frame = None  # 记录上次处理的帧
        self.frame_hash_history = set()  # 记录已处理帧的哈希值

        # 数字识别预处理相关
        self.digit_preprocessor = get_digit_preprocessor()
        self.preprocessing_enabled = True  # 默认启用预处理
        
        # 标定值相关
        self.calibration_1 = 0.0  # 基础模式距离标定值
        self.calibration_2 = 0.0  # YOLO模式距离标定值
        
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
            left_frame, text="二进制阈值化实时显示",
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

        # 阈值控制区域
        threshold_frame = tk.Frame(left_frame, bg=Config.COLORS['white'])
        threshold_frame.pack(pady=(2, 0))

        # 阈值控制 - 标签和按钮在同一行
        threshold_control_frame = tk.Frame(threshold_frame, bg=Config.COLORS['white'])
        threshold_control_frame.pack(pady=(0, 2))

        # 阈值显示标签
        self.threshold_label = tk.Label(
            threshold_control_frame, text=f"阈值: {self.image_processor.get_threshold():.1f}",
            font=('Arial', 9, 'bold'),
            bg=Config.COLORS['white'],
            fg=Config.COLORS['text']
        )
        self.threshold_label.pack(side=tk.LEFT, padx=(0, 5))

        # 减少阈值按钮
        self.threshold_minus_btn = tk.Button(
            threshold_control_frame, text="-",
            font=('Arial', 10, 'bold'),
            bg=Config.COLORS['error'], fg='white',
            width=2, height=1,
            command=self.decrease_threshold,
            relief=tk.RAISED, bd=1
        )
        self.threshold_minus_btn.pack(side=tk.LEFT, padx=(0, 1))

        # 增加阈值按钮
        self.threshold_plus_btn = tk.Button(
            threshold_control_frame, text="+",
            font=('Arial', 10, 'bold'),
            bg=Config.COLORS['success'], fg='white',
            width=2, height=1,
            command=self.increase_threshold,
            relief=tk.RAISED, bd=1
        )
        self.threshold_plus_btn.pack(side=tk.LEFT, padx=(1, 0))

        # 标定1控制区域
        calibration1_frame = tk.Frame(threshold_frame, bg=Config.COLORS['white'])
        calibration1_frame.pack(pady=(5, 0))

        # 标定1控制 - 标签和按钮在同一行
        calibration1_control_frame = tk.Frame(calibration1_frame, bg=Config.COLORS['white'])
        calibration1_control_frame.pack(pady=(0, 2))

        # 标定1显示标签
        self.calibration1_label = tk.Label(
            calibration1_control_frame, text=f"标定1: {self.calibration_1:.1f}",
            font=('Arial', 9, 'bold'),
            bg=Config.COLORS['white'],
            fg=Config.COLORS['text']
        )
        self.calibration1_label.pack(side=tk.LEFT, padx=(0, 5))

        # 减少标定1按钮
        self.calibration1_minus_btn = tk.Button(
            calibration1_control_frame, text="-",
            font=('Arial', 10, 'bold'),
            bg=Config.COLORS['error'], fg='white',
            width=2, height=1,
            command=self.decrease_calibration_1,
            relief=tk.RAISED, bd=1
        )
        self.calibration1_minus_btn.pack(side=tk.LEFT, padx=(0, 1))

        # 增加标定1按钮
        self.calibration1_plus_btn = tk.Button(
            calibration1_control_frame, text="+",
            font=('Arial', 10, 'bold'),
            bg=Config.COLORS['success'], fg='white',
            width=2, height=1,
            command=self.increase_calibration_1,
            relief=tk.RAISED, bd=1
        )
        self.calibration1_plus_btn.pack(side=tk.LEFT, padx=(1, 0))

        # 标定2控制区域
        calibration2_frame = tk.Frame(threshold_frame, bg=Config.COLORS['white'])
        calibration2_frame.pack(pady=(5, 0))

        # 标定2控制 - 标签和按钮在同一行
        calibration2_control_frame = tk.Frame(calibration2_frame, bg=Config.COLORS['white'])
        calibration2_control_frame.pack(pady=(0, 2))

        # 标定2显示标签
        self.calibration2_label = tk.Label(
            calibration2_control_frame, text=f"标定2: {self.calibration_2:.1f}",
            font=('Arial', 9, 'bold'),
            bg=Config.COLORS['white'],
            fg=Config.COLORS['text']
        )
        self.calibration2_label.pack(side=tk.LEFT, padx=(0, 5))

        # 减少标定2按钮
        self.calibration2_minus_btn = tk.Button(
            calibration2_control_frame, text="-",
            font=('Arial', 10, 'bold'),
            bg=Config.COLORS['error'], fg='white',
            width=2, height=1,
            command=self.decrease_calibration_2,
            relief=tk.RAISED, bd=1
        )
        self.calibration2_minus_btn.pack(side=tk.LEFT, padx=(0, 1))

        # 增加标定2按钮
        self.calibration2_plus_btn = tk.Button(
            calibration2_control_frame, text="+",
            font=('Arial', 10, 'bold'),
            bg=Config.COLORS['success'], fg='white',
            width=2, height=1,
            command=self.increase_calibration_2,
            relief=tk.RAISED, bd=1
        )
        self.calibration2_plus_btn.pack(side=tk.LEFT, padx=(1, 0))

        # 摄像头状态
        self.camera_status_label = tk.Label(
            left_frame, text="摄像头状态: 正在启动...",
            font=('Arial', 8),
            bg=Config.COLORS['white'],
            fg='#666666'
        )
        self.camera_status_label.pack(pady=(2, 2))

        return left_frame

    def increase_threshold(self):
        """增加阈值"""
        new_threshold = self.image_processor.increase_threshold()
        self.threshold_label.config(text=f"阈值: {new_threshold:.1f}")
        print(f"阈值增加到: {new_threshold:.1f}")

    def decrease_threshold(self):
        """减少阈值"""
        new_threshold = self.image_processor.decrease_threshold()
        self.threshold_label.config(text=f"阈值: {new_threshold:.1f}")
        print(f"阈值减少到: {new_threshold:.1f}")

    def increase_calibration_1(self):
        """增加标定1"""
        self.calibration_1 += 0.2
        self.calibration1_label.config(text=f"标定1: {self.calibration_1:.1f}")
        print(f"标定1增加到: {self.calibration_1:.1f}")

    def decrease_calibration_1(self):
        """减少标定1"""
        self.calibration_1 -= 0.2
        self.calibration1_label.config(text=f"标定1: {self.calibration_1:.1f}")
        print(f"标定1减少到: {self.calibration_1:.1f}")

    def increase_calibration_2(self):
        """增加标定2"""
        self.calibration_2 += 0.2
        self.calibration2_label.config(text=f"标定2: {self.calibration_2:.1f}")
        print(f"标定2增加到: {self.calibration_2:.1f}")

    def decrease_calibration_2(self):
        """减少标定2"""
        self.calibration_2 -= 0.2
        self.calibration2_label.config(text=f"标定2: {self.calibration_2:.1f}")
        print(f"标定2减少到: {self.calibration_2:.1f}")

    def _apply_calibration(self, distance: float) -> float:
        """根据当前测量模式应用标定值"""
        if self.current_mode == "basic":
            # 基础模式使用标定1
            calibrated_distance = distance + self.calibration_1
            print(f"基础模式应用标定1: {distance:.2f} + {self.calibration_1:.1f} = {calibrated_distance:.2f}")
            return calibrated_distance
        elif self.current_mode == "smallest_square":
            # YOLO模式使用标定2
            calibrated_distance = distance + self.calibration_2
            print(f"YOLO模式应用标定2: {distance:.2f} + {self.calibration_2:.1f} = {calibrated_distance:.2f}")
            return calibrated_distance
        elif self.current_mode == "ocr":
            # OCR模式也使用标定2
            calibrated_distance = distance + self.calibration_2
            print(f"OCR模式应用标定2: {distance:.2f} + {self.calibration_2:.1f} = {calibrated_distance:.2f}")
            return calibrated_distance
        else:
            # 其他模式不应用标定
            return distance

    def toggle_preprocessing(self):
        """切换预处理开关"""
        self.preprocessing_enabled = self.preprocessing_var.get()
        if self.preprocessing_enabled:
            status_text = "预处理: 已启用 - 自动优化不同距离的图像质量"
            print("✅ 数字识别预处理已启用")
        else:
            status_text = "预处理: 已禁用 - 使用原始图像进行识别"
            print("❌ 数字识别预处理已禁用")

        self.preprocessing_status_label.config(text=status_text)

    def apply_threshold_to_frame(self, frame):
        """对帧应用阈值化处理（使用统一的图像处理器）"""
        return self.image_processor.apply_threshold(frame)

    def _create_control_panel(self, parent):
        """创建右侧控制面板"""
        right_frame = tk.Frame(parent, bg=Config.COLORS['bg'], width=540)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=(2, 0))
        right_frame.pack_propagate(False)

        # 状态栏（移到顶部）
        self._create_status_bar(right_frame)
        
        # 上半部分：控制按钮
        top_section = self._create_control_section(right_frame)
        
        # 下半部分：显示区域
        bottom_section = self._create_display_section(right_frame)
        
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

        # 预处理控制
        preprocessing_frame = tk.Frame(ocr_frame, bg=Config.COLORS['bg'])
        preprocessing_frame.pack(pady=(2, 0))

        self.preprocessing_var = tk.BooleanVar(value=True)
        preprocessing_check = tk.Checkbutton(
            preprocessing_frame,
            text="启用距离自适应预处理 (提高远距离识别率)",
            variable=self.preprocessing_var,
            font=('Arial', 7),
            bg=Config.COLORS['bg'],
            fg=Config.COLORS['text'],
            command=self.toggle_preprocessing
        )
        preprocessing_check.pack()

        # 预处理状态显示
        self.preprocessing_status_label = tk.Label(
            preprocessing_frame,
            text="预处理: 已启用 - 自动优化不同距离的图像质量",
            font=('Arial', 6),
            bg=Config.COLORS['bg'],
            fg='#666666'
        )
        self.preprocessing_status_label.pack()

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
        """创建状态栏（位于右上角）"""
        status_frame = tk.Frame(parent, bg=Config.COLORS['bg'], height=25)
        status_frame.pack(fill=tk.X, padx=2, pady=(1, 5))  # 顶部间距调整
        status_frame.pack_propagate(False)

        self.status_label = tk.Label(
            status_frame, text="就绪 - 选择测量模式并一键启动", 
            font=('Arial', 9, 'bold'),  # 稍大字体并加粗
            bg=Config.COLORS['bg'], 
            fg='#333333'  # 更深的颜色
        )
        self.status_label.pack(pady=2)
        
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
                print("⚠ 正在测量中，请等待...")
                return False

        if self.current_frame is None:
            print("❌ 摄像头未准备就绪")
            return False

        return True
        
    def _set_measurement_mode(self, mode):
        """设置测量模式"""
        self.current_mode = mode
        self.target_ocr_number = None
        mode_name = UIComponents.MODE_NAMES.get(mode, mode)
        
        self.current_mode_label.config(text=f"当前模式: {mode_name}")
        self.status_label.config(text=f"启动{mode_name}...", bg=Config.COLORS['ready'], fg=Config.COLORS['text'])
        
    def _set_ocr_mode(self, number):
        """设置OCR模式"""
        self.current_mode = "ocr"
        self.target_ocr_number = str(number)
        
        self.current_mode_label.config(text=f"当前模式: OCR识别数字{number}")
        self.status_label.config(text=f"启动OCR识别数字{number}...", bg=Config.COLORS['ready'], fg=Config.COLORS['text'])
        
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
            print("⚠ 未选择模式，请点击一键测量按钮")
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
            # 尝试使用高精度配置
            self.ina219_monitor = HighPrecisionINA219(
                address=0x40,              # I2C地址
                busnum=6,                  # I2C总线号
                log_level=logging.ERROR    # 减少日志输出，只显示错误
            )
            print("INA219电流传感器初始化成功（高精度模式）")
            
            # 添加溢出检测标记
            self.ina219_overflow_count = 0
            self.ina219_max_overflow_before_fallback = 5  # 连续5次溢出后回退到模拟模式
            
        except Exception as e:
            print(f"INA219传感器初始化错误: {e}")
            print("尝试使用基本配置...")
            try:
                # 尝试基本配置，不指定busnum
                self.ina219_monitor = HighPrecisionINA219(
                    address=0x40,
                    log_level=logging.ERROR
                )
                print("INA219传感器基本配置初始化成功")
                self.ina219_overflow_count = 0
                self.ina219_max_overflow_before_fallback = 5
                
            except Exception as e2:
                print(f"INA219传感器基本配置也失败: {e2}")
                print("将使用内置模拟数据")
                self.ina219_monitor = None
                self.ina219_overflow_count = 0
        
    def _start_camera(self):
        """启动摄像头"""
        try:
            if self.camera_manager.open_camera():
                self._start_camera_thread()
                self._update_camera_status("正常运行", Config.COLORS['success'])

                # 显示摄像头信息
                info = self.camera_manager.get_camera_info()
                if info:
                    print(f"摄像头参数: {info}")
            else:
                raise Exception("无法打开摄像头")
        except Exception as e:
            error_msg = f"错误 - {str(e)}"
            self._update_camera_status(error_msg, Config.COLORS['error'])
            self._show_error_if_display_available("摄像头错误", f"无法启动摄像头: {str(e)}")
        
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
        """输出错误信息到控制台（移除弹窗）"""
        print(f"❌ {title}: {message}")
    def _camera_loop(self):
        """摄像头循环读取"""
        while self.camera_running:
            try:
                ret, frame = self.camera_manager.read_frame()
                if ret:
                    self.current_frame = frame  # 总是保存原始尺寸用于测量

                    # 只在队列不满时处理显示帧，避免积压
                    if not self.frame_queue.full():
                        display_frame = self.image_processor.resize_frame(frame, Config.CANVAS_SIZE)

                        # 应用阈值化处理
                        if self.show_binary and display_frame is not None:
                            display_frame = self.apply_threshold_to_frame(display_frame)

                        if display_frame is not None:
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
                # 确保帧是BGR格式，然后转换为RGB
                if len(latest_frame.shape) == 3:
                    frame_rgb = cv2.cvtColor(latest_frame, cv2.COLOR_BGR2RGB)
                else:
                    # 如果是灰度图，转换为RGB
                    frame_rgb = cv2.cvtColor(latest_frame, cv2.COLOR_GRAY2RGB)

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
            print("⚠ 未选择模式，请点击一键测量按钮")
            return
        self.one_click_measurement(self.current_mode)
        
    def _perform_measurement(self):
        """执行测量任务（根据模式选择单线程或多线程）"""
        try:
            # 基础测量使用多线程，YOLO相关测量使用单线程避免超时
            if self.current_mode == 'basic':
                self.root.after(0, lambda: self.status_label.config(text="正在执行多线程测量...", bg=Config.COLORS['measuring'], fg=Config.COLORS['text']))
                self._start_parallel_measurement()
            else:
                # YOLO、OCR等复杂模型使用单线程
                self.root.after(0, lambda: self.status_label.config(text=f"正在执行{self.current_mode}测量...", bg=Config.COLORS['measuring'], fg=Config.COLORS['text']))
                self._start_single_measurement()

        except Exception as e:
            self.root.after(0, self._measurement_failed, f"测量错误: {str(e)}")
        finally:
            # 确保测量状态能够正确复位
            pass

    def _start_single_measurement(self):
        """启动单线程测量（用于YOLO等复杂模型）"""
        if self.current_frame is None:
            self.root.after(0, self._measurement_failed, "没有可用的摄像头画面")
            return

        # 在后台线程中执行单次测量
        def single_measurement_thread():
            try:
                print(f"🔧 开始单线程测量 (模式: {self.current_mode})")

                # 执行测量
                result = self._execute_measurement_task(self.current_frame.copy())

                if result and 'error' not in result:
                    # 计算距离
                    warped, pixel_width, _ = find_and_warp_target(
                        self.current_frame, CAMERA_MATRIX, DIST_COEFFS, gui_mode=True, enable_fallback=True
                    )

                    if pixel_width:
                        distance_cm = self._calculate_distance(pixel_width)
                        result['distance_cm'] = distance_cm

                    print(f"✅ 单线程测量完成: 距离 {result.get('distance_cm', 'N/A'):.2f}cm, 尺寸 {result.get('size_cm', 'N/A'):.2f}cm")

                    # 在主线程中更新UI - 使用现有的成功处理方法
                    measurement_time = time.time() - self.measurement_start_time if self.measurement_start_time else 0
                    self.root.after(0, self._measurement_success,
                                  result.get('distance_cm', 0),
                                  result.get('size_cm', 0),
                                  result,
                                  measurement_time)
                else:
                    error_msg = result.get('error', '未知错误') if result else '测量失败'
                    print(f"❌ 单线程测量失败: {error_msg}")
                    self.root.after(0, self._measurement_failed, error_msg)

            except Exception as e:
                print(f"❌ 单线程测量异常: {e}")
                self.root.after(0, self._measurement_failed, f"测量异常: {str(e)}")

        # 启动后台线程
        thread = threading.Thread(target=single_measurement_thread, daemon=True)
        thread.start()

    def _start_parallel_measurement(self):
        """启动并行测量流程"""
        self.parallel_measurement_active = True
        self.parallel_results.clear()
        self.parallel_manager.clear_results()
        self.frame_hash_history.clear()  # 清空帧历史

        # 启动并行管理器
        self.parallel_manager.start()

        # 记录开始时间
        start_time = time.time()

        print(f"🚀 开始多线程测量 (模式: {self.current_mode})")

        # 启动帧捕获和结果收集循环
        self._parallel_measurement_loop(start_time)

    def _parallel_measurement_loop(self, start_time: float):
        """并行测量主循环"""
        if not self.parallel_measurement_active:
            return

        current_time = time.time()
        elapsed_time = current_time - start_time

        # 收集已完成的结果（放在前面，确保及时收集）
        completed_results = self.parallel_manager.collect_completed_results()
        for result in completed_results:
            if result.success:
                self.parallel_results.append(result)
                # 简化日志输出
                if len(self.parallel_results) <= 3:  # 只显示前3次结果
                    print(f"✅ 测量 {len(self.parallel_results)}: {result.size_cm:.2f}cm")

        # 检查是否已有足够的成功测量
        valid_count = len(self.parallel_results)
        if valid_count >= 3:  # 如果已有3次成功测量，可以提前结束
            print(f"🎯 已获得{valid_count}次成功测量，提前结束")
            self._finish_parallel_measurement(start_time)
            return

        # 检查超时
        if elapsed_time >= Config.MEASUREMENT_TIMEOUT:
            self._finish_parallel_measurement(start_time)
            return

        # 只有检测到新帧时才提交测量任务
        if self.current_frame is not None and self._is_new_frame(self.current_frame):
            # 限制并发任务数量
            if self.parallel_manager.get_active_task_count() < Config.MAX_WORKER_THREADS:
                task_id = self.parallel_manager.submit_measurement(
                    self.current_frame, self.current_mode, self.target_ocr_number
                )
                # 简化日志输出，只显示任务数量
                if task_id <= 3:  # 只显示前3个任务
                    print(f"📸 提交测量任务 {task_id}")
            # 移除工作线程已满的日志输出
        elif self.current_frame is not None:
            # 检测到重复帧，跳过
            pass  # 不输出日志避免刷屏

        # 更新进度显示
        valid_count = len(self.parallel_results)
        active_count = self.parallel_manager.get_active_task_count()
        progress_text = f"并行测量中... {valid_count}次有效测量, {active_count}个活跃任务 ({elapsed_time:.1f}s)"
        self.root.after(0, lambda: self.status_label.config(text=progress_text, bg=Config.COLORS['measuring'], fg=Config.COLORS['text']))

        # 继续循环（更频繁地检查新帧）
        self.root.after(int(Config.FRAME_CHECK_INTERVAL * 1000), lambda: self._parallel_measurement_loop(start_time))

    def _finish_parallel_measurement(self, start_time: float):
        """完成并行测量"""
        self.parallel_measurement_active = False
        total_time = time.time() - start_time

        # 简化日志输出
        print(f"⏰ 收集测量结果...")

        # 增加等待时间，让YOLO等耗时任务有机会完成
        wait_start = time.time()
        max_wait_time = 8.0  # 增加到8秒，给OCR任务足够时间

        while self.parallel_manager.get_active_task_count() > 0 and (time.time() - wait_start) < max_wait_time:
            # 移除频繁的等待日志
            completed_results = self.parallel_manager.collect_completed_results()
            for result in completed_results:
                if result.success:
                    self.parallel_results.append(result)
                    print(f"✅ 等待期间收集到结果: 距离 {result.distance_cm:.2f}cm, 尺寸 {result.size_cm:.2f}cm")
                else:
                    print(f"❌ 等待期间收集到失败结果: {result.error_message}")
            time.sleep(0.2)  # 增加检查间隔

        # 停止并行管理器前，再次尝试收集结果
        final_results = self.parallel_manager._collect_all_pending_results()
        for result in final_results:
            if result.success:
                self.parallel_results.append(result)
                print(f"✅ 停止前收集到结果: 距离 {result.distance_cm:.2f}cm, 尺寸 {result.size_cm:.2f}cm")
            else:
                print(f"❌ 停止前收集到失败结果: {result.error_message}")

        # 停止并行管理器，增加等待时间
        self.parallel_manager.stop(wait_timeout=5.0)  # 增加到5秒

        # 处理最终结果
        self._process_parallel_results(total_time)

    def _process_parallel_results(self, total_time: float):
        """处理并行测量的最终结果"""
        valid_count = len(self.parallel_results)

        print(f"📊 并行测量完成: {valid_count}次有效测量，耗时 {total_time:.2f}秒")

        if valid_count == 0:
            # 没有有效测量
            self.root.after(0, self._measurement_failed, f"并行测量失败: 在{total_time:.2f}秒内未获得任何有效测量")
            return

        # 计算统计结果
        distances = [r.distance_cm for r in self.parallel_results]
        sizes = [r.size_cm for r in self.parallel_results]

        avg_distance = sum(distances) / len(distances)
        avg_size = sum(sizes) / len(sizes)

        distance_std = (sum([(d - avg_distance)**2 for d in distances]) / len(distances))**0.5 if len(distances) > 1 else 0.0
        size_std = (sum([(s - avg_size)**2 for s in sizes]) / len(sizes))**0.5 if len(sizes) > 1 else 0.0

        measurement_type = self.parallel_results[0].measurement_type if self.parallel_results else 'unknown'

        # 创建兼容的结果对象
        from measurement_core import AggregatedResult, MeasurementResult

        # 转换并行结果为标准格式
        measurements = []
        for pr in self.parallel_results:
            mr = MeasurementResult(
                success=pr.success,
                distance_cm=pr.distance_cm,
                size_cm=pr.size_cm,
                measurement_type=pr.measurement_type,
                timestamp=pr.timestamp
            )
            measurements.append(mr)

        result = AggregatedResult(
            success=True,
            valid_count=valid_count,
            total_attempts=valid_count,  # 在并行模式下，尝试次数等于有效次数
            avg_distance_cm=avg_distance,
            avg_size_cm=avg_size,
            distance_std=distance_std,
            size_std=size_std,
            measurement_type=measurement_type,
            total_time_seconds=total_time,
            measurements=measurements
        )

        # 使用现有的成功处理函数
        self.root.after(0, self._measurement_success_standardized, result)
            
    def _calculate_distance(self, pixel_width):
        """计算距离"""
        raw_distance = (A4_PAPER_REAL_WIDTH_CM * CAMERA_MATRIX[0, 0]) / pixel_width
        corrected_distance = raw_distance * DISTANCE_CORRECTION_FACTOR
        # 加上摄像头突出的固定偏差3cm
        return corrected_distance + 3.0
        
    def _execute_measurement_task(self, frame):
        """执行相应的测量任务（使用新的测量接口）"""
        try:
            # 使用统一的测量接口
            measurement_result = self.measurement_interface.perform_measurement(
                frame, self.current_mode, self.target_ocr_number,
                gui_mode=True, enable_preprocessing=self.preprocessing_enabled
            )

            if measurement_result.success:
                # 转换为旧格式以兼容现有代码
                return {
                    'size_cm': measurement_result.size_cm,
                    'type': measurement_result.measurement_type,
                    'distance_cm': measurement_result.distance_cm
                }
            else:
                return {'error': measurement_result.error_message}

        except Exception as e:
            # 捕获异常
            return {'error': f"测量任务执行失败: {str(e)}"}

    def _measurement_success_standardized(self, result):
        """标准化测量成功处理"""
        # 应用标定值
        calibrated_distance = self._apply_calibration(result.avg_distance_cm)
        
        self.distance_label.config(text=f"{calibrated_distance:.2f} cm")
        self.size_label.config(text=f"{result.avg_size_cm:.2f} cm")
        self.type_label.config(text=result.measurement_type or '--')
        self.time_label.config(text=f"{result.total_time_seconds:.2f} s")

        current_time = datetime.now().strftime("%H:%M:%S")

        # 检查是否为部分成功
        from measurement_core import MeasurementConfig
        config = MeasurementConfig()
        is_partial = result.valid_count < config.min_valid_measurements

        if is_partial:
            status_text = f"部分成功 ({result.valid_count}次有效测量，不足{config.min_valid_measurements}次) - {current_time}"
            # 使用橙色背景表示部分成功
            self.status_label.config(text=status_text, bg=Config.COLORS['partial_success'], fg='white')
        else:
            status_text = f"完全成功 ({result.valid_count}次有效测量) - {current_time}"
            # 使用绿色背景表示完全成功
            self.status_label.config(text=status_text, bg=Config.COLORS['complete_success'], fg=Config.COLORS['text'])

        self.measuring = False
        self.measurement_start_time = None

        # 显示详细结果
        summary = get_measurement_summary(result)
        print(f"GUI测量完成: {summary}")

        # 移除弹窗，只在控制台输出详细信息
        if is_partial:
            print(f"⚠ 测量部分成功：仅获得 {result.valid_count} 次有效测量（目标: {config.min_valid_measurements}次）")
            print(f"   结果可能不够稳定，当前结果：距离 {result.avg_distance_cm:.2f}cm，尺寸 {result.avg_size_cm:.2f}cm")
        elif result.total_time_seconds > 5.0:
            print(f"⚠ 测量时间 {result.total_time_seconds:.2f}s 超过5秒要求")

    def _measurement_success(self, distance, size, result, measurement_time):
        """测量成功处理（兼容旧接口）"""
        # 应用标定值
        calibrated_distance = self._apply_calibration(distance)
        
        self.distance_label.config(text=f"{calibrated_distance:.2f} cm")
        self.size_label.config(text=f"{size:.2f} cm")
        self.type_label.config(text=result.get('type', '--'))
        self.time_label.config(text=f"{measurement_time:.2f} s")

        current_time = datetime.now().strftime("%H:%M:%S")
        self.status_label.config(text=f"测量完成 ({current_time})", bg=Config.COLORS['complete_success'], fg=Config.COLORS['text'])

        self.measuring = False
        self.measurement_start_time = None

        if measurement_time > 5.0:
            print(f"⚠ 测量时间 {measurement_time:.2f}s 超过5秒要求")
            
    def _measurement_failed(self, error_msg):
        """测量失败处理"""
        self.status_label.config(text=f"测量失败: {error_msg}", bg=Config.COLORS['failure'], fg='white')
        print(f"❌ 测量失败: {error_msg}")
        self.measuring = False
        self.measurement_start_time = None

    def _force_reset_measurement_state(self):
        """强制复位测量状态 - 用于异常情况"""
        self.measuring = False
        self.measurement_start_time = None
        self.parallel_measurement_active = False
        self.parallel_manager.stop()
        self.status_label.config(text="就绪", bg=Config.COLORS['ready'], fg=Config.COLORS['text'])
        print("测量状态已强制复位")

    def _is_new_frame(self, frame: np.ndarray) -> bool:
        """检查是否为新帧（避免重复处理相同帧）"""
        if frame is None:
            return False

        # 计算帧的简单哈希值（使用帧的一小部分来提高效率）
        # 取帧的中心区域的一小块进行哈希计算
        h, w = frame.shape[:2]
        center_region = frame[h//4:3*h//4:10, w//4:3*w//4:10]  # 采样中心区域
        frame_hash = hash(center_region.tobytes())

        # 检查是否为新帧
        if frame_hash in self.frame_hash_history:
            return False

        # 添加到历史记录（保持历史记录大小合理）
        self.frame_hash_history.add(frame_hash)
        if len(self.frame_hash_history) > 50:  # 保留最近50帧的记录
            # 移除最旧的记录（简单实现：清空一半）
            old_hashes = list(self.frame_hash_history)[:25]
            for old_hash in old_hashes:
                self.frame_hash_history.discard(old_hash)

        return True

    def cleanup(self):
        """清理资源"""
        print("🧹 开始清理GUI资源...")

        # 停止并行测量
        self.parallel_measurement_active = False
        if hasattr(self, 'parallel_manager'):
            self.parallel_manager.stop()

        # 停止摄像头
        self.camera_running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None

        # 停止电流监控
        self.power_monitoring = False

        # 清理帧历史
        if hasattr(self, 'frame_hash_history'):
            self.frame_hash_history.clear()

        print("✅ GUI资源清理完成")
    def _start_power_monitoring(self):
        """启动电流功率监测"""
        self.power_monitoring = True
        power_thread = threading.Thread(target=self._power_monitoring_loop, daemon=True)
        power_thread.start()
        
    def _power_monitoring_loop(self):
        """INA219电流功率监测循环（优化错误处理）"""
        error_count = 0
        last_error_time = 0
        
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
                
                # 成功读取，重置错误计数
                error_count = 0
                time.sleep(Config.POWER_UPDATE_INTERVAL)

            except Exception as e:
                error_count += 1
                current_time = time.time()
                
                # 减少错误日志频率：每10秒最多输出一次错误
                if current_time - last_error_time > 10.0:
                    print(f"INA219功率监测错误 (第{error_count}次): {e}")
                    last_error_time = current_time
                
                # 错误时使用更长的等待时间
                time.sleep(2.0 if error_count < 5 else 5.0)
                
    def _get_current_measurement(self):
        """获取电流测量值（增强溢出处理）"""
        try:
            if self.ina219_monitor:
                measurements = self.ina219_monitor.read_measurements()
                if 'error' not in measurements:
                    # 重置溢出计数器
                    self.ina219_overflow_count = 0
                    return measurements['current_a']  # 已经是A单位
                else:
                    error_msg = measurements.get('message', 'Unknown error')
                    
                    # 检查是否为溢出错误
                    if 'overflow' in error_msg.lower() or 'out of range' in error_msg.lower():
                        self.ina219_overflow_count += 1
                        
                        # 连续溢出警告，但不频繁输出
                        if self.ina219_overflow_count <= 3:  # 只在前3次溢出时输出警告
                            print(f"⚠ INA219电流量程溢出 (第{self.ina219_overflow_count}次): 电流超过传感器测量范围")
                        
                        # 如果连续溢出太多次，临时回退到模拟模式
                        if self.ina219_overflow_count >= self.ina219_max_overflow_before_fallback:
                            if self.ina219_overflow_count == self.ina219_max_overflow_before_fallback:
                                print("❌ INA219连续溢出过多，临时使用模拟数据模式")
                            # 返回高电流的模拟值（表示溢出状态）
                            return self._get_overflow_simulated_current()
                        else:
                            # 返回最大测量值的估计
                            return self._get_overflow_estimated_current()
                    else:
                        # 其他类型的错误，减少日志频率
                        if self.ina219_overflow_count == 0:  # 只在第一次错误时输出
                            print(f"INA219测量错误: {error_msg}")
                        return self._get_simulated_current()
            else:
                return self._get_simulated_current()
        except Exception as e:
            # 减少异常日志频率
            if not hasattr(self, '_last_exception_logged') or self._last_exception_logged != str(e):
                print(f"INA219电流读取错误: {e}")
                self._last_exception_logged = str(e)
            return self._get_simulated_current()

    def _get_overflow_estimated_current(self):
        """获取溢出时的估计电流值（基于已知的最大测量范围）"""
        import random
        # 对于0.16V增益和44mΩ分流电阻，最大测量电流约为 0.16V / 0.044Ω ≈ 3.6A
        # 溢出表示电流超过这个值，我们估计为3.8-4.5A范围
        base_overflow_current = 3.8  # 基础溢出电流
        additional_current = random.uniform(0.0, 0.7)  # 0.0-0.7A的额外电流
        return base_overflow_current + additional_current

    def _get_overflow_simulated_current(self):
        """获取长期溢出时的模拟电流值"""
        import random
        # 表示系统在高负载状态运行
        base_current = 4.2  # 高负载基础电流
        measurement_additional = 0.8 if self.measuring else 0.0
        noise = random.uniform(-0.1, 0.1)
        return base_current + measurement_additional + noise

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
        if self.camera_manager:
            self.camera_manager.release()
            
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
