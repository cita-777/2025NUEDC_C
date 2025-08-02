#!/usr/bin/env python3
"""
摄像头管理模块
统一管理摄像头初始化、配置和操作，消除重复代码
"""

import cv2
import time
from typing import Optional, List
from vision_core import CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT


class CameraManager:
    """统一的摄像头管理器"""
    
    def __init__(self):
        self.cap: Optional[cv2.VideoCapture] = None
        self.is_opened = False
        
    def open_camera(self, preferred_indices: Optional[List[int]] = None) -> bool:
        """
        打开摄像头设备
        
        Args:
            preferred_indices: 优先尝试的摄像头索引列表，如果为None则使用默认列表
            
        Returns:
            bool: 是否成功打开摄像头
        """
        if preferred_indices is None:
            camera_indices = [CAMERA_INDEX, 0, 1, 2, 3]
        else:
            camera_indices = preferred_indices
            
        for idx in camera_indices:
            print(f"尝试摄像头索引: {idx}")
            
            try:
                cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
                if cap.isOpened():
                    # 应用USU Camera专用配置
                    if self._configure_usu_camera(cap):
                        # 摄像头预热
                        if self._warmup_camera(cap):
                            # 测试读取
                            ret, _ = cap.read()
                            if ret:
                                print(f"✓ 成功打开摄像头索引: {idx}")
                                self.cap = cap
                                self.is_opened = True
                                return True
                    
                    cap.release()
                    
            except Exception as e:
                print(f"摄像头索引 {idx} 打开失败: {e}")
                continue
                
        print("❌ 无法找到可用的摄像头")
        return False
    
    def _configure_usu_camera(self, cap: cv2.VideoCapture) -> bool:
        """
        配置USU Camera专用参数
        
        Args:
            cap: VideoCapture对象
            
        Returns:
            bool: 配置是否成功
        """
        try:
            # USU Camera专用配置
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M','J','P','G'))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
            cap.set(cv2.CAP_PROP_FPS, 30)
            return True
        except Exception as e:
            print(f"USU Camera配置失败: {e}")
            return False
    
    def _warmup_camera(self, cap: cv2.VideoCapture, warmup_frames: int = 5) -> bool:
        """
        摄像头预热
        
        Args:
            cap: VideoCapture对象
            warmup_frames: 预热帧数
            
        Returns:
            bool: 预热是否成功
        """
        try:
            for _ in range(warmup_frames):
                cap.grab()
            return True
        except Exception as e:
            print(f"摄像头预热失败: {e}")
            return False
    
    def read_frame(self):
        """
        读取一帧图像
        
        Returns:
            tuple: (success, frame)
        """
        if not self.is_opened or self.cap is None:
            return False, None
            
        try:
            return self.cap.read()
        except Exception as e:
            print(f"读取帧失败: {e}")
            return False, None
    
    def release(self):
        """释放摄像头资源"""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.is_opened = False
        print("摄像头资源已释放")
    
    def get_camera_info(self) -> dict:
        """
        获取摄像头信息
        
        Returns:
            dict: 摄像头参数信息
        """
        if not self.is_opened or self.cap is None:
            return {}
            
        try:
            return {
                'width': int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                'height': int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                'fps': int(self.cap.get(cv2.CAP_PROP_FPS)),
                'fourcc': int(self.cap.get(cv2.CAP_PROP_FOURCC))
            }
        except Exception as e:
            print(f"获取摄像头信息失败: {e}")
            return {}


def create_camera_manager() -> CameraManager:
    """
    创建并初始化摄像头管理器的便捷函数
    
    Returns:
        CameraManager: 初始化后的摄像头管理器
    """
    manager = CameraManager()
    if manager.open_camera():
        print("摄像头管理器初始化成功")
        info = manager.get_camera_info()
        if info:
            print(f"摄像头参数: {info}")
    else:
        print("摄像头管理器初始化失败")
    
    return manager


# 向后兼容的函数，供现有代码使用
def init_usu_cam():
    """
    向后兼容的USU摄像头初始化函数
    
    Returns:
        cv2.VideoCapture or None: 初始化后的摄像头对象
    """
    manager = CameraManager()
    if manager.open_camera():
        return manager.cap
    return None


if __name__ == "__main__":
    # 测试摄像头管理器
    print("测试摄像头管理器...")
    
    manager = create_camera_manager()
    
    if manager.is_opened:
        print("开始测试读取帧...")
        for i in range(5):
            ret, frame = manager.read_frame()
            if ret:
                print(f"成功读取第 {i+1} 帧，尺寸: {frame.shape}")
            else:
                print(f"读取第 {i+1} 帧失败")
            time.sleep(0.1)
        
        manager.release()
        print("测试完成")
    else:
        print("摄像头管理器初始化失败，无法进行测试")
