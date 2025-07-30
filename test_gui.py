"""
GUI测试脚本 - 验证语法和基本功能
"""

import sys
import tkinter as tk

# 简单测试GUI布局
def test_gui():
    root = tk.Tk()
    root.title("GUI布局测试")
    root.geometry("1024x600")
    
    # 主框架
    main_frame = tk.Frame(root, bg='#f0f0f0')
    main_frame.pack(fill=tk.BOTH, expand=True, padx=3, pady=3)
    
    # 左侧摄像头区域
    left_frame = tk.Frame(main_frame, bg='#ffffff', relief=tk.RAISED, bd=2)
    left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 3))
    
    camera_canvas = tk.Canvas(left_frame, width=480, height=360, bg='#000000')
    camera_canvas.pack(pady=5)
    
    # 右侧控制区域
    right_frame = tk.Frame(main_frame, bg='#f0f0f0', width=520)
    right_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=(3, 0))
    right_frame.pack_propagate(False)
    
    # 上半部分：按钮区域
    top_section = tk.Frame(right_frame, bg='#f0f0f0')
    top_section.pack(fill=tk.X, padx=5, pady=5)
    
    title_label = tk.Label(top_section, text="一键测量装置", font=('Arial', 14, 'bold'))
    title_label.pack(pady=5)
    
    # 测试按钮网格
    buttons_frame = tk.Frame(top_section, bg='#f0f0f0')
    buttons_frame.pack(pady=10)
    
    buttons = [
        ("基本测量\n圆形/三角/正方", "#2196F3"),
        ("最小正方形\n发挥1-2", "#FF9800"),
        ("OCR识别\n发挥3", "#9C27B0"),
        ("旋转测量\n发挥4", "#607D8B")
    ]
    
    for i, (text, color) in enumerate(buttons):
        btn = tk.Button(buttons_frame, text=text, font=('Arial', 10, 'bold'), 
                       bg=color, fg='white', width=15, height=3)
        btn.grid(row=i//2, column=i%2, padx=3, pady=3, sticky='ew')
        
    buttons_frame.grid_columnconfigure(0, weight=1)
    buttons_frame.grid_columnconfigure(1, weight=1)
    
    # 下半部分：结果显示区域
    bottom_section = tk.Frame(right_frame, bg='#f0f0f0')
    bottom_section.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
    
    # 左列：测量结果
    result_frame = tk.LabelFrame(bottom_section, text="测量结果", font=('Arial', 11, 'bold'))
    result_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 2))
    
    # 右列：电流功率
    power_frame = tk.LabelFrame(bottom_section, text="电流功率", font=('Arial', 11, 'bold'))
    power_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(2, 0))
    
    # 测试标签
    for frame, items in [(result_frame, ["距离D: -- cm", "尺寸x: -- cm", "类型: --"]),
                        (power_frame, ["电流SI: 0.00A", "功率P: 0.00W", "最大P: 0.00W"])]:
        for item in items:
            tk.Label(frame, text=item, font=('Arial', 10)).pack(pady=2)
    
    print("GUI布局测试成功！窗口已打开。")
    root.mainloop()

if __name__ == "__main__":
    try:
        test_gui()
    except Exception as e:
        print(f"测试失败: {e}")
        sys.exit(1)
