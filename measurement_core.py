#!/usr/bin/env python3
"""
统一的测量逻辑核心模块
实现标准化的测量策略：5-10次有效测量、4秒超时、平均值计算
适用于基于单目视觉的目标物测量装置
"""

import time
import cv2
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from datetime import datetime

# 导入视觉处理核心模块
from vision_core import (
    find_and_warp_target, CAMERA_MATRIX, DIST_COEFFS, A4_PAPER_REAL_WIDTH_CM,
    DISTANCE_CORRECTION_FACTOR, SIZE_CORRECTION_FACTOR
)

# 导入测量功能模块（避免循环导入）
def get_measurement_functions():
    """延迟导入测量函数以避免循环导入"""
    from test import task_basic_shapes, task_find_smallest_square_YOLO, recognize_digit_in_image
    return task_basic_shapes, task_find_smallest_square_YOLO, recognize_digit_in_image


@dataclass
class MeasurementConfig:
    """测量配置参数"""
    min_valid_measurements: int = 5      # 最少有效测量次数
    max_valid_measurements: int = 10     # 最多有效测量次数
    timeout_seconds: float = 4.0         # 测量超时时间（秒）
    distance_error_threshold: float = 3.0  # 距离误差阈值（cm）
    size_error_threshold: float = 0.7    # 尺寸误差阈值（cm）
    measurement_interval: float = 0.5    # 测量间隔（秒），与INA219采样间隔一致


@dataclass
class MeasurementResult:
    """单次测量结果"""
    success: bool
    distance_cm: Optional[float] = None
    size_cm: Optional[float] = None
    measurement_type: Optional[str] = None
    confidence: Optional[float] = None
    timestamp: Optional[float] = None
    error_message: Optional[str] = None


@dataclass
class AggregatedResult:
    """聚合测量结果"""
    success: bool
    valid_count: int
    total_attempts: int
    avg_distance_cm: Optional[float] = None
    avg_size_cm: Optional[float] = None
    distance_std: Optional[float] = None
    size_std: Optional[float] = None
    measurement_type: Optional[str] = None
    total_time_seconds: Optional[float] = None
    measurements: Optional[List[MeasurementResult]] = None
    error_message: Optional[str] = None


class StandardizedMeasurement:
    """标准化测量类 - 实现统一的测量逻辑"""
    
    def __init__(self, config: Optional[MeasurementConfig] = None):
        """
        初始化标准化测量器
        
        Args:
            config: 测量配置，如果为None则使用默认配置
        """
        self.config = config or MeasurementConfig()
        
    def perform_single_measurement(self, frame: np.ndarray, mode: str, 
                                 target_number: Optional[str] = None) -> MeasurementResult:
        """
        执行单次测量
        
        Args:
            frame: 输入图像帧
            mode: 测量模式 ('basic', 'smallest_square', 'ocr', 'rotation')
            target_number: OCR模式下的目标数字
            
        Returns:
            单次测量结果
        """
        start_time = time.time()
        
        try:
            # 执行透视校正和目标检测
            warped, pixel_width, vertices = find_and_warp_target(
                frame, CAMERA_MATRIX, DIST_COEFFS, gui_mode=True
            )
            
            if warped is None:
                return MeasurementResult(
                    success=False,
                    timestamp=start_time,
                    error_message="未能检测到A4纸目标"
                )
            
            # 计算距离
            distance = self._calculate_distance(pixel_width)
            
            # 执行相应的测量任务
            result = self._execute_measurement_task(warped, mode, target_number)
            
            if result is None:
                return MeasurementResult(
                    success=False,
                    timestamp=start_time,
                    error_message="未能识别目标物"
                )
            
            if isinstance(result, dict) and 'error' in result:
                return MeasurementResult(
                    success=False,
                    timestamp=start_time,
                    error_message=result['error']
                )
            
            # 应用尺寸校正因子
            final_size = result['size_cm'] * SIZE_CORRECTION_FACTOR
            
            # 尺寸有效性检查：小于5.5cm或大于15cm视为无效数据
            if final_size < 5.0 or final_size > 13:
                return MeasurementResult(
                    success=False,
                    timestamp=start_time,
                    error_message=f"尺寸超出有效范围: {final_size:.2f}cm (有效范围: 5.5-15.0cm)"
                )
            
            return MeasurementResult(
                success=True,
                distance_cm=distance,
                size_cm=final_size,
                measurement_type=result.get('type', 'unknown'),
                confidence=result.get('confidence', 1.0),
                timestamp=start_time
            )
            
        except Exception as e:
            return MeasurementResult(
                success=False,
                timestamp=start_time,
                error_message=f"测量错误: {str(e)}"
            )
    
    def _calculate_distance(self, pixel_width: float) -> float:
        """计算距离"""
        raw_distance = (A4_PAPER_REAL_WIDTH_CM * CAMERA_MATRIX[0, 0]) / pixel_width
        corrected_distance = raw_distance * DISTANCE_CORRECTION_FACTOR
        # 加上摄像头突出的固定偏差3cm
        return corrected_distance + 3.0
    
    def _execute_measurement_task(self, warped: np.ndarray, mode: str,
                                target_number: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """执行相应的测量任务"""
        try:
            # 延迟导入测量函数以避免循环导入
            task_basic_shapes, task_find_smallest_square_YOLO, recognize_digit_in_image = get_measurement_functions()

            if mode == 'basic' or mode == 'rotation':
                result, _ = task_basic_shapes(warped, gui_mode=True)
            elif mode == 'smallest_square':
                result, _ = task_find_smallest_square_YOLO(warped, gui_mode=True)
            elif mode == 'ocr':
                if target_number is not None:
                    recognition_result = recognize_digit_in_image(warped, target_number, gui_mode=True)
                    if recognition_result['success']:
                        result = recognition_result['result']
                    else:
                        return {'error': recognition_result['error_message']}
                else:
                    return {'error': "OCR目标数字未设置"}
            else:
                return {'error': f"未知的测量模式: {mode}"}

            return result
        except Exception as e:
            return {'error': f"测量任务执行失败: {str(e)}"}

    def _is_measurement_valid(self, current: MeasurementResult,
                            previous_measurements: List[MeasurementResult]) -> bool:
        """
        判断测量是否有效（基于与之前测量的误差）

        Args:
            current: 当前测量结果
            previous_measurements: 之前的有效测量结果列表

        Returns:
            是否为有效测量
        """
        if not current.success or not previous_measurements:
            return current.success

        # 计算与之前测量的误差
        distance_errors = []
        size_errors = []

        for prev in previous_measurements:
            if prev.success:
                distance_error = abs(current.distance_cm - prev.distance_cm)
                size_error = abs(current.size_cm - prev.size_cm)
                distance_errors.append(distance_error)
                size_errors.append(size_error)

        if not distance_errors:  # 没有有效的之前测量
            return True

        # 检查误差是否超过阈值
        max_distance_error = max(distance_errors)
        max_size_error = max(size_errors)

        if max_distance_error > self.config.distance_error_threshold:
            return False
        if max_size_error > self.config.size_error_threshold:
            return False

        return True

    def _calculate_statistics(self, measurements: List[MeasurementResult]) -> Tuple[float, float, float, float]:
        """
        计算测量统计数据

        Args:
            measurements: 有效测量结果列表

        Returns:
            (平均距离, 距离标准差, 平均尺寸, 尺寸标准差)
        """
        distances = [m.distance_cm for m in measurements if m.success]
        sizes = [m.size_cm for m in measurements if m.success]

        if not distances or not sizes:
            return 0.0, 0.0, 0.0, 0.0

        # 计算平均值
        avg_distance = sum(distances) / len(distances)
        avg_size = sum(sizes) / len(sizes)

        # 计算标准差
        distance_std = (sum([(d - avg_distance)**2 for d in distances]) / len(distances))**0.5
        size_std = (sum([(s - avg_size)**2 for s in sizes]) / len(sizes))**0.5

        return avg_distance, distance_std, avg_size, size_std

    def perform_measurement_sequence(self, frame_source, mode: str,
                                   target_number: Optional[str] = None,
                                   progress_callback: Optional[callable] = None) -> AggregatedResult:
        """
        执行完整的测量序列（5-10次有效测量，4秒超时）

        Args:
            frame_source: 图像帧源（可以是摄像头对象或图像获取函数）
            mode: 测量模式
            target_number: OCR模式下的目标数字
            progress_callback: 进度回调函数，接收 (valid_count, total_attempts, current_result)

        Returns:
            聚合测量结果
        """
        start_time = time.time()
        valid_measurements = []
        all_measurements = []
        attempt_count = 0

        print(f"\n==================== 开始标准化测量序列 ====================")
        print(f"目标: {self.config.min_valid_measurements}-{self.config.max_valid_measurements}次有效测量")
        print(f"超时: {self.config.timeout_seconds}秒")
        print(f"模式: {mode}" + (f", 目标数字: {target_number}" if target_number else ""))

        while (len(valid_measurements) < self.config.max_valid_measurements and
               (time.time() - start_time) < self.config.timeout_seconds):

            attempt_count += 1
            print(f"\n--- 第 {attempt_count} 次测量尝试 ---")

            # 获取当前帧
            try:
                if hasattr(frame_source, 'read'):
                    # 摄像头对象
                    ret, frame = frame_source.read()
                    if not ret:
                        print("!! 无法获取图像，跳过本次测量")
                        continue
                elif callable(frame_source):
                    # 图像获取函数
                    frame = frame_source()
                    if frame is None:
                        print("!! 无法获取图像，跳过本次测量")
                        continue
                else:
                    # 直接传入的图像
                    frame = frame_source
            except Exception as e:
                print(f"!! 获取图像失败: {e}")
                continue

            # 执行单次测量
            measurement = self.perform_single_measurement(frame, mode, target_number)
            all_measurements.append(measurement)

            if measurement.success:
                # 检查测量是否有效
                if self._is_measurement_valid(measurement, valid_measurements):
                    valid_measurements.append(measurement)
                    print(f"  ✓ 有效测量 {len(valid_measurements)}/{self.config.max_valid_measurements}")
                    print(f"    距离: {measurement.distance_cm:.2f}cm, 尺寸: {measurement.size_cm:.2f}cm")

                    # 调用进度回调
                    if progress_callback:
                        progress_callback(len(valid_measurements), attempt_count, measurement)

                    # 检查是否达到最少有效测量次数
                    if len(valid_measurements) >= self.config.min_valid_measurements:
                        elapsed_time = time.time() - start_time
                        print(f"  ★ 已达到最少有效测量次数，耗时: {elapsed_time:.2f}秒")

                        # 如果还有时间，继续尝试获得更多测量
                        if elapsed_time < self.config.timeout_seconds * 0.8:  # 80%时间内完成
                            print(f"  → 继续尝试获得更多测量数据...")
                        else:
                            print(f"  → 时间充裕度不足，结束测量")
                            break
                else:
                    print(f"  ✗ 测量误差过大，无效测量")
                    print(f"    距离: {measurement.distance_cm:.2f}cm, 尺寸: {measurement.size_cm:.2f}cm")
            else:
                print(f"  ✗ 测量失败: {measurement.error_message}")

            # 测量间隔
            time.sleep(self.config.measurement_interval)

        # 计算最终结果
        total_time = time.time() - start_time

        # 如果有任何有效测量，都计算统计结果并显示
        if len(valid_measurements) > 0:
            avg_distance, distance_std, avg_size, size_std = self._calculate_statistics(valid_measurements)
            measurement_type = valid_measurements[0].measurement_type if valid_measurements else None

            # 判断是否达到理想的测量次数
            is_ideal_count = len(valid_measurements) >= self.config.min_valid_measurements

            if is_ideal_count:
                print(f"\n==================== 测量序列完成 ====================")
                print(f"有效测量: {len(valid_measurements)}/{attempt_count}")
                print(f"总耗时: {total_time:.2f}秒")
                print(f"平均距离: {avg_distance:.2f} ± {distance_std:.2f} cm")
                print(f"平均尺寸: {avg_size:.2f} ± {size_std:.2f} cm")

                return AggregatedResult(
                    success=True,
                    valid_count=len(valid_measurements),
                    total_attempts=attempt_count,
                    avg_distance_cm=avg_distance,
                    avg_size_cm=avg_size,
                    distance_std=distance_std,
                    size_std=size_std,
                    measurement_type=measurement_type,
                    total_time_seconds=total_time,
                    measurements=valid_measurements
                )
            else:
                # 超时但有部分有效测量 - 仍然返回结果但标记为部分成功
                print(f"\n==================== 测量序列部分完成（超时） ====================")
                print(f"有效测量: {len(valid_measurements)}/{attempt_count} (目标: {self.config.min_valid_measurements})")
                print(f"总耗时: {total_time:.2f}秒")
                print(f"平均距离: {avg_distance:.2f} ± {distance_std:.2f} cm")
                print(f"平均尺寸: {avg_size:.2f} ± {size_std:.2f} cm")
                print(f"⚠ 注意: 测量次数不足，结果可能不够稳定")

                return AggregatedResult(
                    success=True,  # 改为True，因为有有效测量结果
                    valid_count=len(valid_measurements),
                    total_attempts=attempt_count,
                    avg_distance_cm=avg_distance,
                    avg_size_cm=avg_size,
                    distance_std=distance_std,
                    size_std=size_std,
                    measurement_type=measurement_type,
                    total_time_seconds=total_time,
                    measurements=valid_measurements
                )
        else:
            # 完全没有有效测量
            error_msg = f"测量完全失败: 在{total_time:.2f}秒内未获得任何有效测量"

            print(f"\n==================== 测量序列完全失败 ====================")
            print(f"有效测量: 0/{attempt_count}")
            print(f"总耗时: {total_time:.2f}秒")
            print(f"失败原因: {error_msg}")

            return AggregatedResult(
                success=False,
                valid_count=0,
                total_attempts=attempt_count,
                total_time_seconds=total_time,
                measurements=all_measurements,
                error_message=error_msg
            )


# 便利函数
def create_measurement_config(min_measurements: int = 5, max_measurements: int = 10,
                            timeout: float = 4.0, distance_threshold: float = 3.0,
                            size_threshold: float = 0.7) -> MeasurementConfig:
    """
    创建测量配置的便利函数

    Args:
        min_measurements: 最少有效测量次数
        max_measurements: 最多有效测量次数
        timeout: 超时时间（秒）
        distance_threshold: 距离误差阈值（cm）
        size_threshold: 尺寸误差阈值（cm）

    Returns:
        测量配置对象
    """
    return MeasurementConfig(
        min_valid_measurements=min_measurements,
        max_valid_measurements=max_measurements,
        timeout_seconds=timeout,
        distance_error_threshold=distance_threshold,
        size_error_threshold=size_threshold
    )


def perform_standardized_measurement(frame_source, mode: str, target_number: Optional[str] = None,
                                   config: Optional[MeasurementConfig] = None,
                                   progress_callback: Optional[callable] = None) -> AggregatedResult:
    """
    执行标准化测量的便利函数

    Args:
        frame_source: 图像帧源
        mode: 测量模式 ('basic', 'smallest_square', 'ocr', 'rotation')
        target_number: OCR模式下的目标数字
        config: 测量配置，如果为None则使用默认配置
        progress_callback: 进度回调函数

    Returns:
        聚合测量结果
    """
    measurement_engine = StandardizedMeasurement(config)
    return measurement_engine.perform_measurement_sequence(
        frame_source, mode, target_number, progress_callback
    )


def get_measurement_summary(result: AggregatedResult) -> str:
    """
    获取测量结果摘要字符串

    Args:
        result: 聚合测量结果

    Returns:
        格式化的结果摘要
    """
    if result.success:
        # 检查是否为部分成功（有测量结果但次数不足）
        config = MeasurementConfig()  # 使用默认配置获取最小测量次数
        is_partial = result.valid_count < config.min_valid_measurements

        status = "部分成功" if is_partial else "完全成功"
        warning = " (测量次数不足)" if is_partial else ""

        return (f"测量{status}: {result.valid_count}次有效测量{warning}, "
                f"距离 {result.avg_distance_cm:.2f}±{result.distance_std:.2f}cm, "
                f"尺寸 {result.avg_size_cm:.2f}±{result.size_std:.2f}cm, "
                f"耗时 {result.total_time_seconds:.2f}s")
    else:
        return (f"测量失败: {result.valid_count}/{result.total_attempts}次有效测量, "
                f"耗时 {result.total_time_seconds:.2f}s, "
                f"错误: {result.error_message}")


# 兼容性函数 - 为了保持与现有代码的兼容性
def legacy_measurement_loop(cap, mode: str, target_number: Optional[str] = None,
                          min_valid: int = 5) -> Dict[str, Any]:
    """
    兼容旧版本测量循环的函数

    Args:
        cap: 摄像头对象
        mode: 测量模式
        target_number: OCR目标数字
        min_valid: 最少有效测量次数

    Returns:
        兼容格式的测量结果
    """
    config = create_measurement_config(min_measurements=min_valid, max_measurements=10)
    result = perform_standardized_measurement(cap, mode, target_number, config)

    if result.success:
        return {
            'success': True,
            'valid_measurements': result.measurements,
            'avg_distance': result.avg_distance_cm,
            'avg_size': result.avg_size_cm,
            'distance_std': result.distance_std,
            'size_std': result.size_std,
            'measurement_type': result.measurement_type,
            'total_time': result.total_time_seconds
        }
    else:
        return {
            'success': False,
            'error': result.error_message,
            'valid_count': result.valid_count,
            'total_attempts': result.total_attempts
        }
