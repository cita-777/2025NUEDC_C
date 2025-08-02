#!/usr/bin/env python3
"""
图像处理工具模块
统一管理阈值化处理、图像预处理等功能，消除重复代码
"""

import cv2
import numpy as np
from typing import Optional, Tuple
from vision_core import A4_PAPER_REAL_WIDTH_CM


class ImageProcessor:
    """统一的图像处理器"""
    
    def __init__(self, default_threshold: float = 64.0):
        """
        初始化图像处理器
        
        Args:
            default_threshold: 默认阈值（与vision_core.py保持一致）
        """
        self.threshold_value = default_threshold
        self.threshold_step = 0.5
        
    def apply_threshold(self, frame: np.ndarray, threshold: Optional[float] = None) -> Optional[np.ndarray]:
        """
        对帧应用阈值化处理（与vision_core.py保持一致的逻辑）
        
        Args:
            frame: 输入图像
            threshold: 阈值，如果为None则使用实例的阈值
            
        Returns:
            处理后的二进制图像（BGR格式）
        """
        if frame is None:
            return None
        
        # 使用指定阈值或实例阈值
        thresh_val = threshold if threshold is not None else self.threshold_value
        
        # 转换为灰度图
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 1. 先进行高斯模糊，减少噪声（与vision_core.py保持一致）
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # 2. 应用固定阈值（与vision_core.py保持一致）
        _, binary = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY)
        
        # 3. 转换回BGR格式以便显示
        binary_bgr = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
        
        return binary_bgr
    
    def apply_threshold_gray(self, frame: np.ndarray, threshold: Optional[float] = None) -> Optional[np.ndarray]:
        """
        对帧应用阈值化处理，返回灰度图像
        
        Args:
            frame: 输入图像
            threshold: 阈值，如果为None则使用实例阈值
            
        Returns:
            处理后的二进制图像（灰度格式）
        """
        if frame is None:
            return None
        
        # 使用指定阈值或实例阈值
        thresh_val = threshold if threshold is not None else self.threshold_value
        
        # 转换为灰度图
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 1. 先进行高斯模糊，减少噪声（与vision_core.py保持一致）
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # 2. 应用固定阈值（与vision_core.py保持一致）
        _, binary = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY)
        
        return binary
    
    def increase_threshold(self) -> float:
        """
        增加阈值
        
        Returns:
            新的阈值
        """
        self.threshold_value = min(255.0, self.threshold_value + self.threshold_step)
        return self.threshold_value
    
    def decrease_threshold(self) -> float:
        """
        减少阈值
        
        Returns:
            新的阈值
        """
        self.threshold_value = max(0.0, self.threshold_value - self.threshold_step)
        return self.threshold_value
    
    def set_threshold(self, threshold: float) -> float:
        """
        设置阈值
        
        Args:
            threshold: 新的阈值
            
        Returns:
            设置后的阈值（经过范围限制）
        """
        self.threshold_value = max(0.0, min(255.0, threshold))
        return self.threshold_value
    
    def get_threshold(self) -> float:
        """
        获取当前阈值
        
        Returns:
            当前阈值
        """
        return self.threshold_value
    
    def set_threshold_step(self, step: float):
        """
        设置阈值调整步长
        
        Args:
            step: 新的步长
        """
        self.threshold_step = max(0.1, step)  # 最小步长0.1
    
    def resize_frame(self, frame: np.ndarray, target_size: Tuple[int, int]) -> Optional[np.ndarray]:
        """
        调整帧大小
        
        Args:
            frame: 输入图像
            target_size: 目标尺寸 (width, height)
            
        Returns:
            调整后的图像
        """
        if frame is None:
            return None
        
        try:
            return cv2.resize(frame, target_size)
        except Exception as e:
            print(f"调整图像尺寸失败: {e}")
            return None
    
    def calculate_cm_per_pixel(self, warped_image: np.ndarray) -> float:
        """
        计算厘米每像素比例
        
        Args:
            warped_image: 透视校正后的图像
            
        Returns:
            厘米每像素比例
        """
        if warped_image is None:
            return 0.0
        
        return A4_PAPER_REAL_WIDTH_CM / warped_image.shape[1]


# 全局图像处理器实例
_global_processor = None


def get_image_processor() -> ImageProcessor:
    """
    获取全局图像处理器实例
    
    Returns:
        ImageProcessor: 全局图像处理器
    """
    global _global_processor
    if _global_processor is None:
        _global_processor = ImageProcessor()
    return _global_processor


def apply_threshold_to_frame(frame: np.ndarray, threshold: Optional[float] = None) -> Optional[np.ndarray]:
    """
    便捷函数：对帧应用阈值化处理
    
    Args:
        frame: 输入图像
        threshold: 阈值，如果为None则使用全局处理器的阈值
        
    Returns:
        处理后的二进制图像（BGR格式）
    """
    processor = get_image_processor()
    return processor.apply_threshold(frame, threshold)


def apply_threshold_to_frame_gray(frame: np.ndarray, threshold: Optional[float] = None) -> Optional[np.ndarray]:
    """
    便捷函数：对帧应用阈值化处理，返回灰度图像
    
    Args:
        frame: 输入图像
        threshold: 阈值，如果为None则使用全局处理器的阈值
        
    Returns:
        处理后的二进制图像（灰度格式）
    """
    processor = get_image_processor()
    return processor.apply_threshold_gray(frame, threshold)


def set_global_threshold(threshold: float) -> float:
    """
    设置全局阈值
    
    Args:
        threshold: 新的阈值
        
    Returns:
        设置后的阈值
    """
    processor = get_image_processor()
    return processor.set_threshold(threshold)


def get_global_threshold() -> float:
    """
    获取全局阈值
    
    Returns:
        当前全局阈值
    """
    processor = get_image_processor()
    return processor.get_threshold()


if __name__ == "__main__":
    # 测试图像处理器
    print("测试图像处理器...")
    
    # 创建测试图像
    test_image = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
    
    processor = ImageProcessor()
    print(f"初始阈值: {processor.get_threshold()}")
    
    # 测试阈值化
    binary_image = processor.apply_threshold(test_image)
    if binary_image is not None:
        print(f"阈值化成功，输出图像尺寸: {binary_image.shape}")
    
    # 测试阈值调整
    new_threshold = processor.increase_threshold()
    print(f"增加后阈值: {new_threshold}")
    
    new_threshold = processor.decrease_threshold()
    print(f"减少后阈值: {new_threshold}")
    
    print("测试完成")
