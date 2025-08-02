#!/usr/bin/env python3
"""
测量接口模块
统一管理测量相关功能，提供清晰的接口供GUI调用
"""

from typing import Optional, Dict, Any, Callable
import numpy as np
from dataclasses import dataclass

# 导入现有的测量功能
from test import (
    task_basic_shapes, task_find_smallest_square_YOLO, recognize_digit_in_image
)
from vision_core import (
    find_and_warp_target, CAMERA_MATRIX, DIST_COEFFS, A4_PAPER_REAL_WIDTH_CM,
    DISTANCE_CORRECTION_FACTOR
)


@dataclass
class MeasurementResult:
    """测量结果数据结构"""
    success: bool
    distance_cm: Optional[float] = None
    size_cm: Optional[float] = None
    measurement_type: Optional[str] = None
    timestamp: Optional[float] = None
    error_message: Optional[str] = None
    raw_result: Optional[Dict[str, Any]] = None


class MeasurementInterface:
    """统一的测量接口"""
    
    def __init__(self):
        """初始化测量接口"""
        self.supported_modes = {
            'basic': self._execute_basic_measurement,
            'smallest_square': self._execute_smallest_square_measurement,
            'ocr': self._execute_ocr_measurement,
            'rotation': self._execute_rotation_measurement
        }
    
    def perform_measurement(self, frame: np.ndarray, mode: str,
                          target_number: Optional[str] = None,
                          gui_mode: bool = True,
                          enable_preprocessing: bool = True) -> MeasurementResult:
        """
        执行测量
        
        Args:
            frame: 输入图像帧
            mode: 测量模式 ('basic', 'smallest_square', 'ocr', 'rotation')
            target_number: OCR模式的目标数字
            gui_mode: 是否为GUI模式
            
        Returns:
            MeasurementResult: 测量结果
        """
        if mode not in self.supported_modes:
            return MeasurementResult(
                success=False,
                error_message=f"不支持的测量模式: {mode}"
            )
        
        try:
            # 首先进行透视校正
            warped, pixel_width, vertices = find_and_warp_target(
                frame, CAMERA_MATRIX, DIST_COEFFS, gui_mode=gui_mode, enable_fallback=True
            )
            
            if warped is None:
                return MeasurementResult(
                    success=False,
                    error_message="透视校正失败，无法检测到A4纸"
                )
            
            # 计算距离
            distance_cm = self._calculate_distance(pixel_width) if pixel_width else None
            
            # 执行具体的测量任务
            measurement_func = self.supported_modes[mode]
            result = measurement_func(warped, target_number, gui_mode, enable_preprocessing)
            
            if result.success:
                result.distance_cm = distance_cm
                
            return result
            
        except Exception as e:
            return MeasurementResult(
                success=False,
                error_message=f"测量执行异常: {str(e)}"
            )
    
    def _calculate_distance(self, pixel_width: float) -> float:
        """
        计算距离
        
        Args:
            pixel_width: A4纸的像素宽度
            
        Returns:
            距离（厘米）
        """
        raw_distance = (A4_PAPER_REAL_WIDTH_CM * CAMERA_MATRIX[0, 0]) / pixel_width
        corrected_distance = raw_distance * DISTANCE_CORRECTION_FACTOR
        # 加上摄像头突出的固定偏差3cm
        return corrected_distance + 3.0
    
    def _execute_basic_measurement(self, warped: np.ndarray,
                                 target_number: Optional[str],
                                 gui_mode: bool,
                                 enable_preprocessing: bool = True) -> MeasurementResult:
        """执行基本测量"""
        try:
            result, _ = task_basic_shapes(warped, gui_mode=gui_mode)
            
            if result and 'size_cm' in result:
                return MeasurementResult(
                    success=True,
                    size_cm=result['size_cm'],
                    measurement_type=result.get('type', 'Basic Shape'),
                    raw_result=result
                )
            else:
                return MeasurementResult(
                    success=False,
                    error_message="基本测量未检测到有效图形"
                )
                
        except Exception as e:
            return MeasurementResult(
                success=False,
                error_message=f"基本测量执行失败: {str(e)}"
            )
    
    def _execute_smallest_square_measurement(self, warped: np.ndarray,
                                           target_number: Optional[str],
                                           gui_mode: bool,
                                           enable_preprocessing: bool = True) -> MeasurementResult:
        """执行最小正方形测量"""
        try:
            result, _ = task_find_smallest_square_YOLO(warped, gui_mode=gui_mode)
            
            if result and 'size_cm' in result:
                return MeasurementResult(
                    success=True,
                    size_cm=result['size_cm'],
                    measurement_type=result.get('type', 'YOLO-Detected Square'),
                    raw_result=result
                )
            else:
                return MeasurementResult(
                    success=False,
                    error_message="YOLO模型未检测到正方形"
                )
                
        except Exception as e:
            return MeasurementResult(
                success=False,
                error_message=f"最小正方形测量执行失败: {str(e)}"
            )
    
    def _execute_ocr_measurement(self, warped: np.ndarray,
                               target_number: Optional[str],
                               gui_mode: bool,
                               enable_preprocessing: bool = True) -> MeasurementResult:
        """执行OCR测量"""
        if target_number is None:
            return MeasurementResult(
                success=False,
                error_message="OCR测量需要指定目标数字"
            )
        
        try:
            recognition_result = recognize_digit_in_image(warped, target_number, gui_mode=gui_mode, enable_preprocessing=enable_preprocessing)
            
            if recognition_result['success']:
                result = recognition_result['result']
                return MeasurementResult(
                    success=True,
                    size_cm=result['size_cm'],
                    measurement_type=f"OCR-{result['number']}",
                    raw_result=result
                )
            else:
                return MeasurementResult(
                    success=False,
                    error_message=recognition_result['error_message']
                )
                
        except Exception as e:
            return MeasurementResult(
                success=False,
                error_message=f"OCR测量执行失败: {str(e)}"
            )
    
    def _execute_rotation_measurement(self, warped: np.ndarray,
                                    target_number: Optional[str],
                                    gui_mode: bool,
                                    enable_preprocessing: bool = True) -> MeasurementResult:
        """执行旋转测量（使用基本测量逻辑）"""
        # 旋转测量实际上使用基本测量逻辑，因为透视校正已经处理了旋转
        return self._execute_basic_measurement(warped, target_number, gui_mode, enable_preprocessing)
    
    def get_supported_modes(self) -> list:
        """
        获取支持的测量模式列表
        
        Returns:
            支持的模式列表
        """
        return list(self.supported_modes.keys())
    
    def is_mode_supported(self, mode: str) -> bool:
        """
        检查是否支持指定的测量模式
        
        Args:
            mode: 测量模式
            
        Returns:
            是否支持
        """
        return mode in self.supported_modes


# 全局测量接口实例
_global_measurement_interface = None


def get_measurement_interface() -> MeasurementInterface:
    """
    获取全局测量接口实例
    
    Returns:
        MeasurementInterface: 全局测量接口
    """
    global _global_measurement_interface
    if _global_measurement_interface is None:
        _global_measurement_interface = MeasurementInterface()
    return _global_measurement_interface


def perform_single_measurement(frame: np.ndarray, mode: str, 
                             target_number: Optional[str] = None,
                             gui_mode: bool = True) -> MeasurementResult:
    """
    便捷函数：执行单次测量
    
    Args:
        frame: 输入图像帧
        mode: 测量模式
        target_number: OCR模式的目标数字
        gui_mode: 是否为GUI模式
        
    Returns:
        MeasurementResult: 测量结果
    """
    interface = get_measurement_interface()
    return interface.perform_measurement(frame, mode, target_number, gui_mode)


if __name__ == "__main__":
    # 测试测量接口
    print("测试测量接口...")
    
    interface = MeasurementInterface()
    
    print(f"支持的测量模式: {interface.get_supported_modes()}")
    
    for mode in interface.get_supported_modes():
        print(f"模式 '{mode}' 是否支持: {interface.is_mode_supported(mode)}")
    
    print("测试完成")
