#!/usr/bin/env python3
"""
测试阈值化GUI功能的简化版本
用于验证阈值化逻辑是否正确实现
"""

import tkinter as tk
from tkinter import ttk
import numpy as np
from PIL import Image, ImageTk

class ThresholdTestGUI:
    """简化的阈值测试GUI"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("阈值化测试")
        self.root.geometry("600x400")
        
        # 阈值相关变量
        self.threshold_value = 64.0   # 初始阈值（与vision_core.py保持一致）
        self.threshold_step = 0.5     # 每次调整的步长
        
        self.setup_ui()
        self.create_test_image()
        
    def setup_ui(self):
        """设置UI"""
        # 主框架
        main_frame = tk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 标题
        title_label = tk.Label(
            main_frame, text="二进制阈值化测试", 
            font=('Arial', 14, 'bold')
        )
        title_label.pack(pady=(0, 10))
        
        # 图像显示区域
        self.image_canvas = tk.Canvas(
            main_frame, 
            width=400, 
            height=300, 
            bg='#000000'
        )
        self.image_canvas.pack(pady=(0, 10))
        
        # 阈值控制区域
        control_frame = tk.Frame(main_frame)
        control_frame.pack()
        
        # 阈值显示标签
        self.threshold_label = tk.Label(
            control_frame, text=f"阈值: {self.threshold_value:.1f}",
            font=('Arial', 12, 'bold')
        )
        self.threshold_label.pack(pady=(0, 10))
        
        # 按钮框架
        button_frame = tk.Frame(control_frame)
        button_frame.pack()
        
        # 减少阈值按钮
        minus_btn = tk.Button(
            button_frame, text="-", 
            font=('Arial', 14, 'bold'),
            bg='#F44336', fg='white',
            width=4, height=1,
            command=self.decrease_threshold
        )
        minus_btn.pack(side=tk.LEFT, padx=(0, 10))
        
        # 增加阈值按钮
        plus_btn = tk.Button(
            button_frame, text="+", 
            font=('Arial', 14, 'bold'),
            bg='#4CAF50', fg='white',
            width=4, height=1,
            command=self.increase_threshold
        )
        plus_btn.pack(side=tk.LEFT, padx=(10, 0))
        
        # 说明文字
        info_label = tk.Label(
            main_frame, 
            text="使用 + 和 - 按钮调整阈值，观察二进制图像变化\n步长: 0.5，范围: 0-255",
            font=('Arial', 10),
            fg='#666666'
        )
        info_label.pack(pady=(20, 0))
        
    def create_test_image(self):
        """创建测试图像"""
        # 创建一个渐变测试图像
        width, height = 400, 300
        test_image = np.zeros((height, width), dtype=np.uint8)
        
        # 创建水平渐变
        for x in range(width):
            intensity = int(255 * x / width)
            test_image[:, x] = intensity
            
        # 添加一些几何形状用于测试
        # 添加矩形
        test_image[50:100, 50:150] = 200
        test_image[150:200, 200:300] = 100
        test_image[220:270, 80:180] = 150
        
        self.original_image = test_image
        self.update_display()
        
    def apply_threshold_to_image(self, image):
        """应用阈值化处理（与vision_core.py保持一致的逻辑）"""
        if image is None:
            return None
        
        # 1. 先进行高斯模糊，减少噪声（与vision_core.py保持一致）
        import cv2
        blurred = cv2.GaussianBlur(image, (5, 5), 0)
        
        # 2. 应用固定阈值（与vision_core.py保持一致）
        _, binary = cv2.threshold(blurred, self.threshold_value, 255, cv2.THRESH_BINARY)
        
        return binary
        
    def increase_threshold(self):
        """增加阈值"""
        self.threshold_value = min(255.0, self.threshold_value + self.threshold_step)
        self.threshold_label.config(text=f"阈值: {self.threshold_value:.1f}")
        self.update_display()
        print(f"阈值增加到: {self.threshold_value:.1f}")

    def decrease_threshold(self):
        """减少阈值"""
        self.threshold_value = max(0.0, self.threshold_value - self.threshold_step)
        self.threshold_label.config(text=f"阈值: {self.threshold_value:.1f}")
        self.update_display()
        print(f"阈值减少到: {self.threshold_value:.1f}")
        
    def update_display(self):
        """更新显示"""
        try:
            # 应用阈值化
            binary_image = self.apply_threshold_to_image(self.original_image)
            
            if binary_image is not None:
                # 转换为PIL图像
                pil_image = Image.fromarray(binary_image)
                photo = ImageTk.PhotoImage(pil_image)
                
                # 更新画布
                self.image_canvas.delete("all")
                center_x, center_y = 200, 150
                self.image_canvas.create_image(center_x, center_y, image=photo, anchor=tk.CENTER)
                self.image_canvas.image = photo  # 保持引用
                
        except Exception as e:
            print(f"显示更新错误: {e}")

def main():
    """主函数"""
    try:
        import cv2
        print(f"OpenCV 版本: {cv2.__version__}")
        
        root = tk.Tk()
        app = ThresholdTestGUI(root)
        root.mainloop()
        
    except ImportError as e:
        print(f"导入错误: {e}")
        print("请确保安装了所需的依赖包：")
        print("pip install opencv-python pillow")
    except Exception as e:
        print(f"程序运行错误: {e}")

if __name__ == "__main__":
    main()
