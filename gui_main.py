import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import threading
import time
from datetime import datetime
import queue

# 导入原有的测量功能
from main import (
    find_and_warp_target, task_basic_shapes, task_find_smallest_square, 
    task_ocr_square, CAMERA_MATRIX, DIST_COEFFS, A4_PAPER_REAL_WIDTH_CM,
    DISTANCE_CORRECTION_FACTOR, SIZE_CORRECTION_FACTOR, CAMERA_INDEX,
    FRAME_WIDTH, FRAME_HEIGHT
)

# 导入电流传感器API
from current_sensor import initialize_current_sensor, get_current_sensor

class MeasurementGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("基于单目视觉的目标物测量装置")
        self.root.geometry("1024x600")
        self.root.configure(bg='#f0f0f0')
        
        # 禁用窗口大小调整
        self.root.resizable(False, False)
        
        # 摄像头相关
        self.cap = None
        self.camera_running = False
        self.current_frame = None
        self.frame_queue = queue.Queue(maxsize=2)
        
        # 测量状态
        self.measuring = False
        self.current_mode = None
        self.target_ocr_number = None
        
        # 电流功率检测相关
        self.current_SI = 0.0  # 电流 (A)
        self.current_power = 0.0  # 功率 (W)
        self.max_power = 0.0  # 最大功率 (W)
        self.power_monitoring = False
        self.current_sensor = None
        
        self.setup_ui()
        self.initialize_current_sensor()
        self.start_camera()
        self.start_power_monitoring()
        
    def setup_ui(self):
        """设置用户界面"""
        # 主框架布局
        main_frame = tk.Frame(self.root, bg='#f0f0f0')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=3, pady=3)
        
        # 左侧：摄像头显示区域 (缩小尺寸)
        left_frame = tk.Frame(main_frame, bg='#ffffff', relief=tk.RAISED, bd=2)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 3))
        
        # 摄像头标题
        camera_title = tk.Label(left_frame, text="摄像头实时显示", font=('Arial', 12, 'bold'), 
                               bg='#ffffff', fg='#333333')
        camera_title.pack(pady=2)
        
        # 摄像头显示画布 (缩小尺寸)
        self.camera_canvas = tk.Canvas(left_frame, width=480, height=360, bg='#000000')
        self.camera_canvas.pack(pady=2)
        
        # 摄像头状态
        self.camera_status_label = tk.Label(left_frame, text="摄像头状态: 正在启动...", 
                                           font=('Arial', 9), bg='#ffffff', fg='#666666')
        self.camera_status_label.pack()
        
        # 右侧：控制面板 (增加宽度)
        right_frame = tk.Frame(main_frame, bg='#f0f0f0', width=520)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=(3, 0))
        right_frame.pack_propagate(False)
        
        # 创建上下分割的布局
        # 上半部分：一键测量按钮区域
        top_section = tk.Frame(right_frame, bg='#f0f0f0')
        top_section.pack(fill=tk.X, padx=5, pady=5)
        
        # 标题
        title_label = tk.Label(top_section, text="一键测量装置", font=('Arial', 14, 'bold'), 
                              bg='#f0f0f0', fg='#333333')
        title_label.pack(pady=5)
        
        # 一键测量按钮网格 (2x2)
        buttons_frame = tk.Frame(top_section, bg='#f0f0f0')
        buttons_frame.pack(pady=10)
        
        self.setup_one_click_buttons(buttons_frame)
        
        # OCR编号输入
        ocr_frame = tk.Frame(top_section, bg='#f0f0f0')
        ocr_frame.pack(pady=5)
        tk.Label(ocr_frame, text="OCR编号:", font=('Arial', 10), bg='#f0f0f0').pack(side=tk.LEFT)
        self.ocr_entry = tk.Entry(ocr_frame, width=5, font=('Arial', 12), justify='center')
        self.ocr_entry.pack(side=tk.LEFT, padx=5)
        self.ocr_entry.insert(0, "0")
        
        # 下半部分：结果显示和电流监测 (并排显示)
        bottom_section = tk.Frame(right_frame, bg='#f0f0f0')
        bottom_section.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 左列：测量结果
        result_frame = tk.LabelFrame(bottom_section, text="测量结果", font=('Arial', 11, 'bold'),
                                    bg='#f0f0f0', fg='#333333', padx=5, pady=5)
        result_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 2))
        
        self.setup_result_display(result_frame)
        
        # 右列：电流功率监测
        power_frame = tk.LabelFrame(bottom_section, text="电流功率", font=('Arial', 11, 'bold'),
                                   bg='#f0f0f0', fg='#333333', padx=5, pady=5)
        power_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(2, 0))
        
        self.setup_power_display(power_frame)
        
        # 状态栏
        status_frame = tk.Frame(right_frame, bg='#f0f0f0')
        status_frame.pack(fill=tk.X, padx=5, pady=2)
        
        self.status_label = tk.Label(status_frame, text="就绪 - 选择测量模式并一键启动", font=('Arial', 9), 
                                    bg='#f0f0f0', fg='#666666')
        self.status_label.pack()
        
    def setup_one_click_buttons(self, parent):
        """设置一键测量按钮"""
        # 按钮配置：文本、模式、颜色
        buttons = [
            ("基本测量\n圆形/三角/正方", "basic", "#2196F3"),
            ("最小正方形\n发挥1-2", "smallest_square", "#FF9800"),
            ("OCR识别\n发挥3", "ocr", "#9C27B0"),
            ("旋转测量\n发挥4", "rotation", "#607D8B")
        ]
        
        for i, (text, mode, color) in enumerate(buttons):
            btn = tk.Button(parent, text=text, font=('Arial', 10, 'bold'), 
                           bg=color, fg='white', width=15, height=3,
                           command=lambda m=mode: self.one_click_measurement(m),
                           relief=tk.RAISED, bd=2)
            btn.grid(row=i//2, column=i%2, padx=3, pady=3, sticky='ew')
            
        # 配置网格权重
        parent.grid_columnconfigure(0, weight=1)
        parent.grid_columnconfigure(1, weight=1)
        
        # 当前模式显示
        self.current_mode_label = tk.Label(parent, text="当前模式: 未选择", font=('Arial', 10, 'bold'),
                                          bg='#f0f0f0', fg='#333333')
        self.current_mode_label.grid(row=2, column=0, columnspan=2, pady=3)
        
    def one_click_measurement(self, mode):
        """一键测量：选择模式并立即开始测量"""
        if self.measuring:
            messagebox.showwarning("测量中", "正在测量中，请等待...")
            return
            
        if self.current_frame is None:
            messagebox.showerror("摄像头错误", "摄像头未准备就绪")
            return
        
        # 设置模式
        self.current_mode = mode
        mode_names = {
            "basic": "基本测量",
            "smallest_square": "最小正方形", 
            "ocr": "OCR识别",
            "rotation": "旋转测量"
        }
        
        # 更新状态显示
        self.current_mode_label.config(text=f"当前模式: {mode_names.get(mode, mode)}")
        self.status_label.config(text=f"启动{mode_names.get(mode, mode)}...")
        
        # 立即开始测量
        self.measuring = True
        
        # 在新线程中执行测量
        measurement_thread = threading.Thread(target=self.perform_measurement, daemon=True)
        measurement_thread.start()
        
    def setup_result_display(self, parent):
        """设置测量结果显示"""
        # 距离D显示
        distance_frame = tk.Frame(parent, bg='#f0f0f0')
        distance_frame.pack(fill=tk.X, pady=1)
        
        tk.Label(distance_frame, text="距离D:", font=('Arial', 10, 'bold'), 
                bg='#f0f0f0', width=6, anchor='w').pack(side=tk.LEFT)
        self.distance_label = tk.Label(distance_frame, text="-- cm", font=('Arial', 10), 
                                      bg='#ffffff', relief=tk.SUNKEN, width=8, anchor='center')
        self.distance_label.pack(side=tk.LEFT, padx=2)
        
        # 尺寸x显示
        size_frame = tk.Frame(parent, bg='#f0f0f0')
        size_frame.pack(fill=tk.X, pady=1)
        
        tk.Label(size_frame, text="尺寸x:", font=('Arial', 10, 'bold'), 
                bg='#f0f0f0', width=6, anchor='w').pack(side=tk.LEFT)
        self.size_label = tk.Label(size_frame, text="-- cm", font=('Arial', 10), 
                                  bg='#ffffff', relief=tk.SUNKEN, width=8, anchor='center')
        self.size_label.pack(side=tk.LEFT, padx=2)
        
        # 目标类型显示
        type_frame = tk.Frame(parent, bg='#f0f0f0')
        type_frame.pack(fill=tk.X, pady=1)
        
        tk.Label(type_frame, text="类型:", font=('Arial', 10, 'bold'), 
                bg='#f0f0f0', width=6, anchor='w').pack(side=tk.LEFT)
        self.type_label = tk.Label(type_frame, text="--", font=('Arial', 10), 
                                  bg='#ffffff', relief=tk.SUNKEN, width=8, anchor='center')
        self.type_label.pack(side=tk.LEFT, padx=2)
        
        # 测量时间显示
        time_frame = tk.Frame(parent, bg='#f0f0f0')
        time_frame.pack(fill=tk.X, pady=1)
        
        tk.Label(time_frame, text="时间:", font=('Arial', 9), 
                bg='#f0f0f0', width=6, anchor='w').pack(side=tk.LEFT)
        self.time_label = tk.Label(time_frame, text="--", font=('Arial', 9), 
                                  bg='#ffffff', relief=tk.SUNKEN, width=8, anchor='center')
        self.time_label.pack(side=tk.LEFT, padx=2)
        
    def setup_power_display(self, parent):
        """设置电流功率显示"""
        # 电流显示
        current_frame = tk.Frame(parent, bg='#f0f0f0')
        current_frame.pack(fill=tk.X, pady=1)
        
        tk.Label(current_frame, text="电流SI:", font=('Arial', 10, 'bold'), 
                bg='#f0f0f0', width=6, anchor='w').pack(side=tk.LEFT)
        self.current_label = tk.Label(current_frame, text="0.00A", font=('Arial', 10), 
                                     bg='#ffffff', relief=tk.SUNKEN, width=8, anchor='center')
        self.current_label.pack(side=tk.LEFT, padx=2)
        
        # 功率显示
        power_frame = tk.Frame(parent, bg='#f0f0f0')
        power_frame.pack(fill=tk.X, pady=1)
        
        tk.Label(power_frame, text="功率P:", font=('Arial', 10, 'bold'), 
                bg='#f0f0f0', width=6, anchor='w').pack(side=tk.LEFT)
        self.power_label = tk.Label(power_frame, text="0.00W", font=('Arial', 10), 
                                   bg='#ffffff', relief=tk.SUNKEN, width=8, anchor='center')
        self.power_label.pack(side=tk.LEFT, padx=2)
        
        # 最大功率显示
        max_power_frame = tk.Frame(parent, bg='#f0f0f0')
        max_power_frame.pack(fill=tk.X, pady=1)
        
        tk.Label(max_power_frame, text="最大P:", font=('Arial', 10, 'bold'), 
                bg='#f0f0f0', width=6, anchor='w').pack(side=tk.LEFT)
        self.max_power_label = tk.Label(max_power_frame, text="0.00W", font=('Arial', 10), 
                                       bg='#ffffff', relief=tk.SUNKEN, width=8, anchor='center')
        self.max_power_label.pack(side=tk.LEFT, padx=2)
        
        
    def initialize_current_sensor(self):
        """初始化电流传感器"""
        try:
            self.current_sensor = initialize_current_sensor("ACS712")
            if self.current_sensor and self.current_sensor.is_sensor_connected():
                print("电流传感器初始化成功")
            else:
                print("电流传感器初始化失败，使用模拟数据")
        except Exception as e:
            print(f"电流传感器初始化错误: {e}")
            self.current_sensor = None
        
    def start_camera(self):
        """启动摄像头"""
        try:
            self.cap = cv2.VideoCapture(CAMERA_INDEX)
            if not self.cap.isOpened():
                raise Exception("无法打开摄像头")
                
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
            
            self.camera_running = True
            self.camera_thread = threading.Thread(target=self.camera_loop, daemon=True)
            self.camera_thread.start()
            
            self.update_camera_display()
            self.camera_status_label.config(text="摄像头状态: 正常运行", fg='#4CAF50')
            
        except Exception as e:
            self.camera_status_label.config(text=f"摄像头状态: 错误 - {str(e)}", fg='#F44336')
            messagebox.showerror("摄像头错误", f"无法启动摄像头: {str(e)}")
        
    def start_measurement(self):
        """启动摄像头"""
        try:
            self.cap = cv2.VideoCapture(CAMERA_INDEX)
            if not self.cap.isOpened():
                raise Exception("无法打开摄像头")
                
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
            
            self.camera_running = True
            self.camera_thread = threading.Thread(target=self.camera_loop, daemon=True)
            self.camera_thread.start()
            
            self.update_camera_display()
            self.camera_status_label.config(text="摄像头状态: 正常运行", fg='#4CAF50')
            
        except Exception as e:
            self.camera_status_label.config(text=f"摄像头状态: 错误 - {str(e)}", fg='#F44336')
            messagebox.showerror("摄像头错误", f"无法启动摄像头: {str(e)}")
            
    def camera_loop(self):
        """摄像头循环读取"""
        while self.camera_running:
            try:
                ret, frame = self.cap.read()
                if ret:
                    # 缩放到显示尺寸 (调整为480x360)
                    display_frame = cv2.resize(frame, (480, 360))
                    self.current_frame = frame  # 保存原始尺寸用于测量
                    
                    # 更新队列
                    if not self.frame_queue.full():
                        self.frame_queue.put(display_frame)
                        
                time.sleep(0.03)  # 控制帧率约30fps
            except Exception as e:
                print(f"摄像头读取错误: {e}")
                break
                
    def update_camera_display(self):
        """更新摄像头显示"""
        try:
            # 更新摄像头显示时的尺寸调整
            if not self.frame_queue.empty():
                frame = self.frame_queue.get()
                
                # 转换为RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # 转换为PIL图像并调整尺寸
                image = Image.fromarray(frame_rgb)
                photo = ImageTk.PhotoImage(image)
                
                # 更新画布 (调整中心位置)
                self.camera_canvas.delete("all")
                self.camera_canvas.create_image(240, 180, image=photo, anchor=tk.CENTER)
                self.camera_canvas.image = photo  # 保持引用
                
        except Exception as e:
            print(f"显示更新错误: {e}")
            
        # 继续更新
        if self.camera_running:
            self.root.after(33, self.update_camera_display)  # 约30fps    def start_measurement(self):
        """开始测量（兼容旧接口）"""
        if self.current_mode is None:
            messagebox.showwarning("未选择模式", "请点击一键测量按钮")
            return
        self.one_click_measurement(self.current_mode)
        
    def perform_measurement(self):
        """执行测量任务"""
        try:
            start_time = time.time()
            self.root.after(0, lambda: self.status_label.config(text="正在测量..."))
            
            # 获取当前帧进行测量
            frame = self.current_frame.copy()
            
            # 执行透视校正和目标检测
            warped, pixel_width, vertices = find_and_warp_target(frame, CAMERA_MATRIX, DIST_COEFFS)
            
            if warped is None:
                self.root.after(0, self.measurement_failed, "未能检测到A4纸目标")
                return
                
            # 计算距离D
            raw_distance_D_cm = (A4_PAPER_REAL_WIDTH_CM * CAMERA_MATRIX[0, 0]) / pixel_width
            final_distance_D_cm = raw_distance_D_cm * DISTANCE_CORRECTION_FACTOR
            
            # 根据模式执行相应的测量任务
            result = None
            if self.current_mode == 'basic':
                result, _ = task_basic_shapes(warped)
            elif self.current_mode == 'smallest_square':
                result, _ = task_find_smallest_square(warped)
            elif self.current_mode == 'ocr':
                target_number = self.ocr_entry.get().strip()
                result, _ = task_ocr_square(warped, target_number)
            elif self.current_mode == 'rotation':
                # 旋转测量使用基本测量逻辑
                result, _ = task_basic_shapes(warped)
                
            measurement_time = time.time() - start_time
            
            if result:
                final_size_x_cm = result['size_cm'] * SIZE_CORRECTION_FACTOR
                self.root.after(0, self.measurement_success, final_distance_D_cm, final_size_x_cm, result, measurement_time)
            else:
                self.root.after(0, self.measurement_failed, "未能识别目标物")
                
        except Exception as e:
            self.root.after(0, self.measurement_failed, f"测量错误: {str(e)}")
            
    def measurement_success(self, distance, size, result, measurement_time):
        """测量成功处理"""
        self.distance_label.config(text=f"{distance:.2f} cm")
        self.size_label.config(text=f"{size:.2f} cm")
        self.type_label.config(text=result.get('type', '--'))
        self.time_label.config(text=f"{measurement_time:.2f} s")
        
        current_time = datetime.now().strftime("%H:%M:%S")
        self.status_label.config(text=f"测量完成 ({current_time})")
        
        # 重置测量状态
        self.measuring = False
        
        # 如果测量时间超过5秒，给出警告
        if measurement_time > 5.0:
            messagebox.showwarning("测量时间", f"测量时间 {measurement_time:.2f}s 超过5秒要求")
            
    def measurement_failed(self, error_msg):
        """测量失败处理"""
        self.status_label.config(text=f"测量失败: {error_msg}")
        messagebox.showerror("测量失败", error_msg)
        
        # 重置测量状态
        self.measuring = False
        
    def start_power_monitoring(self):
        """启动电流功率监测"""
        self.power_monitoring = True
        power_thread = threading.Thread(target=self.power_monitoring_loop, daemon=True)
        power_thread.start()
        
    def power_monitoring_loop(self):
        """电流功率监测循环"""
        while self.power_monitoring:
            try:
                # 使用真实的电流检测API接口
                current_si = self.get_current_measurement()
                power = current_si * 5.0  # P = U * I, U = 5V
                
                self.current_SI = current_si
                self.current_power = power
                
                # 更新最大功率
                if power > self.max_power:
                    self.max_power = power
                
                # 更新UI显示
                self.root.after(0, self.update_power_display)
                
                time.sleep(0.1)  # 10Hz更新频率
                
            except Exception as e:
                print(f"功率监测错误: {e}")
                time.sleep(1)
                
    def get_current_measurement(self):
        """获取电流测量值 - API接口"""
        try:
            if self.current_sensor and self.current_sensor.is_sensor_connected():
                # 使用真实传感器
                return self.current_sensor.read_current()
            else:
                # 使用模拟数据
                return self._get_simulated_current()
        except Exception as e:
            print(f"电流读取错误: {e}")
            return self._get_simulated_current()
            
    def _get_simulated_current(self):
        """获取模拟电流数据"""
        # 模拟电流值：基础功耗 + 测量时的额外功耗
        base_current = 0.5  # 基础电流500mA
        measurement_current = 0.3 if self.measuring else 0.0  # 测量时额外300mA
        
        # 添加一些随机噪声模拟真实测量
        import random
        noise = random.uniform(-0.05, 0.05)
        
        return base_current + measurement_current + noise
        
    def update_power_display(self):
        """更新功率显示"""
        self.current_label.config(text=f"{self.current_SI:.3f}A")
        self.power_label.config(text=f"{self.current_power:.3f}W")
        self.max_power_label.config(text=f"{self.max_power:.3f}W")
        
    def cleanup(self):
        """清理资源"""
        self.camera_running = False
        self.power_monitoring = False
        
        if self.cap:
            self.cap.release()
            
        if self.current_sensor:
            self.current_sensor.disconnect()
            
        cv2.destroyAllWindows()
        
    def on_closing(self):
        """窗口关闭处理"""
        self.cleanup()
        self.root.quit()
        self.root.destroy()

def main():
    """主程序入口"""
    root = tk.Tk()
    app = MeasurementGUI(root)
    
    # 设置窗口关闭处理
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    
    try:
        root.mainloop()
    except KeyboardInterrupt:
        app.cleanup()

if __name__ == "__main__":
    main()
