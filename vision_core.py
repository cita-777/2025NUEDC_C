#!/usr/bin/env python3
"""
视觉处理核心模块
包含透视校正、目标检测等基础视觉功能
从test.py中提取出来避免循环导入
"""

import cv2
import numpy as np
import time
import math
from itertools import combinations
from ultralytics import YOLO

# ==============================================================================
# --- 配置参数 ---
# ==============================================================================

CAMERA_MATRIX = np.array([
    [2.83586361e+03, 0.00000000e+00, 2.04444627e+03],
    [0.00000000e+00, 2.81939387e+03, 1.03487161e+03],
    [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]
], dtype=np.float32)

DIST_COEFFS = np.array([
    4.62732362e-02, 6.54926398e-01, 5.51777858e-04,
    7.10733927e-03, -2.33075206e+00
], dtype=np.float32)

A4_PAPER_REAL_WIDTH_CM = 29.7
A4_PAPER_REAL_HEIGHT_CM = 21.0
CAMERA_INDEX = 1
FRAME_WIDTH = 3840
FRAME_HEIGHT = 2160
WARPED_IMAGE_WIDTH = 594
WARPED_IMAGE_HEIGHT = 420
DISTANCE_CORRECTION_FACTOR = 1.0
SIZE_CORRECTION_FACTOR = 1.0

# 模型路径
MODEL_PATH = "best.pt"
NUM_MODEL_PATH = "num.pt"

# 阈值化参数
DEFAULT_THRESHOLD = 64.0  # 默认阈值
GAUSSIAN_KERNEL_SIZE = (5, 5)  # 高斯模糊核大小

# ==============================================================================
# --- 辅助几何计算函数 ---
# ==============================================================================

def get_angle(p1, p2, p3):
    """计算由p1-p2-p3三点在p2点构成的角度"""
    v1 = np.array(p1) - np.array(p2)
    v2 = np.array(p3) - np.array(p2)
    # Handle potential zero vectors
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    if norm_v1 == 0 or norm_v2 == 0:
        return 180.0 # Or some other default, cannot form an angle
    cosine_angle = np.dot(v1, v2) / (norm_v1 * norm_v2)
    angle = np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))
    return angle

def get_dist(p1, p2):
    """计算两点之间的欧几里得距离"""
    return np.linalg.norm(np.array(p1) - np.array(p2))

def order_points(pts):
    """对4个顶点进行排序：左上, 右上, 右下, 左下"""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmax(diff)]
    rect[3] = pts[np.argmin(diff)]
    return rect

# ==============================================================================
# --- A4纸检测和透视校正 ---
# ==============================================================================

def find_and_warp_target(frame, K, D, gui_mode=False, enable_fallback=True):
    """
    改进的A4纸检测函数，包含基于实测数据的面积过滤和安全区域优先检测机制
    
    Args:
        frame: 输入图像
        K: 相机内参矩阵
        D: 畸变系数
        gui_mode: 是否为GUI模式
        enable_fallback: 是否启用安全区域回退机制
    
    Returns:
        tuple: (warped_image, pixel_width, vertices)
    """
    # 基于实测数据的面积范围 (远距离110000, 近距离650000, 加20%容忍度)
    MIN_CONTOUR_AREA = 85000    # 远距离110000 * 0.8
    MAX_CONTOUR_AREA = 800000   # 近距离650000 * 1.25
    
    # 安全区域定义 (基于实测A4纸位置) - 添加容忍度扩展
    TOLERANCE_PIXELS = 50  # 容忍度：向外扩展50像素
    SAFE_REGION_BASE = {
        'x_start': 380 * 4,  # 转换为原始图像坐标 (3840/960 = 4)
        'y_start': 140 * 4,  # 转换为原始图像坐标 (2160/540 = 4)
        'x_end': 630 * 4,
        'y_end': 460 * 4
    }
    
    # 应用容忍度扩展安全区域
    SAFE_REGION_EXTENDED = {
        'x_start': max(0, SAFE_REGION_BASE['x_start'] - TOLERANCE_PIXELS),
        'y_start': max(0, SAFE_REGION_BASE['y_start'] - TOLERANCE_PIXELS), 
        'x_end': min(3840, SAFE_REGION_BASE['x_end'] + TOLERANCE_PIXELS),
        'y_end': min(2160, SAFE_REGION_BASE['y_end'] + TOLERANCE_PIXELS)
    }
    
    undistorted_frame = cv2.undistort(frame, K, D, None)
    debug_frame = undistorted_frame.copy()

    print(f"优先检测区域: ({SAFE_REGION_EXTENDED['x_start']}, {SAFE_REGION_EXTENDED['y_start']}) 到 ({SAFE_REGION_EXTENDED['x_end']}, {SAFE_REGION_EXTENDED['y_end']})")

    # --- 针对黑色边框外轮廓的预处理 ---
    gray = cv2.cvtColor(undistorted_frame, cv2.COLOR_BGR2GRAY)

    # 1. 先进行高斯模糊，减少噪声
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 方法2: 改进的固定阈值
    _, binary = cv2.threshold(blurred, 64, 255, cv2.THRESH_BINARY)

    # 选择效果更好的二值化结果
    binary = binary  # 您可以测试哪个效果更好

    # 3. 反转图像
    binary_inv = cv2.bitwise_not(binary)

    # 4. 形态学操作 - 先闭运算连接断开的边缘，再开运算去除噪声
    # 使用更大的kernel来连接断开的边缘
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    binary_inv = cv2.morphologyEx(binary_inv, cv2.MORPH_CLOSE, kernel_close, iterations=2)

    # 使用较小的kernel去除小噪声
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    binary_inv = cv2.morphologyEx(binary_inv, cv2.MORPH_OPEN, kernel_open, iterations=1)

    # 只在非GUI模式下显示调试窗口
    if not gui_mode:
        cv2.imshow("Debug: Binary for Outer Contour", cv2.resize(binary_inv, (960, 540)))

    # --- 查找轮廓，现在应该能找到黑框的外轮廓 ---
    contours, _ = cv2.findContours(binary_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        print("未找到轮廓")
        # 如果启用回退机制，使用安全区域
        if enable_fallback:
            return _create_safe_region_fallback(undistorted_frame, SAFE_REGION_BASE, gui_mode)
        return None, None, None

    # 按面积排序
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    print("找到 {} 个轮廓".format(len(contours)))

    # 首先尝试在安全区域内寻找A4纸
    priority_contours = []
    other_contours = []
    
    for i, c in enumerate(contours):
        area = cv2.contourArea(c)
        
        # 使用基于实测数据的面积过滤
        if area < MIN_CONTOUR_AREA or area > MAX_CONTOUR_AREA:
            continue
            
        # 获取轮廓的边界框
        x, y, w, h = cv2.boundingRect(c)
        center_x = x + w // 2
        center_y = y + h // 2
        
        # 检查轮廓中心是否在扩展的安全区域内
        if (SAFE_REGION_EXTENDED['x_start'] <= center_x <= SAFE_REGION_EXTENDED['x_end'] and 
            SAFE_REGION_EXTENDED['y_start'] <= center_y <= SAFE_REGION_EXTENDED['y_end']):
            priority_contours.append((i, c, area))
            print("轮廓 {}: 在优先区域内，面积 {:.0f}".format(i, area))
        else:
            other_contours.append((i, c, area))
            print("轮廓 {}: 在优先区域外，面积 {:.0f}".format(i, area))

    # 处理轮廓的顺序：优先处理安全区域内的轮廓
    ordered_contours = priority_contours + other_contours

    for i, c, area in ordered_contours:
        print("检查轮廓 {}: 面积 {:.0f}".format(i, area))
        
        # 四边形检测
        perimeter = cv2.arcLength(c, True)
        if perimeter == 0:
            continue

        approx = cv2.approxPolyDP(c, 0.02 * perimeter, True)

        if len(approx) == 4:
            # 额外的几何验证：检查是否为合理的矩形
            vertices = approx.reshape(4, 2)
            
            # 计算四个角的角度，应该接近90度
            angles = []
            for j in range(4):
                p1 = vertices[j]
                p2 = vertices[(j + 1) % 4]
                p3 = vertices[(j + 2) % 4]
                angle = get_angle(p1, p2, p3)
                angles.append(angle)
            
            # 检查角度是否接近90度 (容忍度±15度)
            angle_valid = all(75 <= angle <= 105 for angle in angles)
            
            if angle_valid:
                is_priority = (i, c, area) in priority_contours
                region_text = "优先区域内" if is_priority else "优先区域外"
                print("✓ 找到符合条件的四边形A4纸 ({}), 面积: {:.0f}".format(region_text, area))

                target_contour = approx

                # 计算像素宽度
                rect = cv2.minAreaRect(c)
                (w_pixel, h_pixel) = rect[1]
                pixel_width_for_D_calc = max(w_pixel, h_pixel)

                # 绘制调试信息
                cv2.drawContours(debug_frame, [target_contour], -1, (0, 255, 0), 5)
                
                # 在调试图像上标注是否为优先区域
                if is_priority:
                    cv2.putText(debug_frame, "PRIORITY REGION", 
                               (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                # 只在非GUI模式下显示调试窗口
                if not gui_mode:
                    cv2.imshow("Debug: A4 Detection Success", cv2.resize(debug_frame, (960, 540)))

                # 透视变换
                sorted_vertices = order_points(target_contour.reshape(4, 2))
                dst_pts = np.array([[0, 0], [WARPED_IMAGE_WIDTH - 1, 0],
                                  [WARPED_IMAGE_WIDTH - 1, WARPED_IMAGE_HEIGHT - 1],
                                  [0, WARPED_IMAGE_HEIGHT - 1]], dtype="float32")
                M = cv2.getPerspectiveTransform(sorted_vertices, dst_pts)
                warped_image = cv2.warpPerspective(undistorted_frame, M, (WARPED_IMAGE_WIDTH, WARPED_IMAGE_HEIGHT))

                return warped_image, pixel_width_for_D_calc, sorted_vertices
            else:
                print("轮廓 {}: 角度验证失败 {}".format(i, [f"{a:.1f}°" for a in angles]))

    print("❌ 未找到符合条件的A4纸轮廓")
    # 如果启用回退机制，使用安全区域
    if enable_fallback:
        print("⚠ 启用安全区域回退机制")
        return _create_safe_region_fallback(undistorted_frame, SAFE_REGION_BASE, gui_mode)
    
    return None, None, None

def _create_safe_region_fallback(undistorted_frame, safe_region, gui_mode=False):
    """
    创建基于安全区域的回退检测结果
    
    Args:
        undistorted_frame: 去畸变后的图像
        safe_region: 安全区域定义字典
        gui_mode: 是否为GUI模式
    
    Returns:
        tuple: (warped_image, estimated_pixel_width, safe_vertices)
    """
    print(f"使用安全区域: ({safe_region['x_start']}, {safe_region['y_start']}) 到 ({safe_region['x_end']}, {safe_region['y_end']})")
    
    # 定义源点（安全区域的四个角点）
    src_pts = np.array([
        [safe_region['x_start'], safe_region['y_start']],    # 左上
        [safe_region['x_end'], safe_region['y_start']],      # 右上
        [safe_region['x_end'], safe_region['y_end']],        # 右下
        [safe_region['x_start'], safe_region['y_end']]       # 左下
    ], dtype="float32")
    
    # 目标点
    dst_pts = np.array([
        [0, 0],
        [WARPED_IMAGE_WIDTH - 1, 0],
        [WARPED_IMAGE_WIDTH - 1, WARPED_IMAGE_HEIGHT - 1],
        [0, WARPED_IMAGE_HEIGHT - 1]
    ], dtype="float32")
    
    # 透视变换
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped_image = cv2.warpPerspective(undistorted_frame, M, (WARPED_IMAGE_WIDTH, WARPED_IMAGE_HEIGHT))
    
    # 估算pixel_width（用于距离计算）
    safe_width = safe_region['x_end'] - safe_region['x_start']
    estimated_pixel_width = safe_width * 0.85  # 假设A4纸占安全区域的85%
    
    # 在缩放后的图像上绘制安全区域
    if not gui_mode:
        # 先缩放图像
        display_frame = cv2.resize(undistorted_frame, (960, 540))
        
        # 获取原始图像尺寸
        orig_height, orig_width = undistorted_frame.shape[:2]
        
        # 计算缩放比例
        scale_x = 960 / orig_width
        scale_y = 540 / orig_height
        
        # 计算缩放后的坐标
        scaled_x_start = int(safe_region['x_start'] * scale_x)
        scaled_y_start = int(safe_region['y_start'] * scale_y)
        scaled_x_end = int(safe_region['x_end'] * scale_x)
        scaled_y_end = int(safe_region['y_end'] * scale_y)
        
        # 在缩放后的图像上绘制安全区域
        cv2.rectangle(display_frame, 
                     (scaled_x_start, scaled_y_start),
                     (scaled_x_end, scaled_y_end),
                     (0, 255, 255), 3)  # 黄色矩形
        cv2.putText(display_frame, "SAFE REGION", 
                   (scaled_x_start, max(10, scaled_y_start - 5)),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        cv2.imshow("Debug: Safe Region Fallback", display_frame)
    
    print(f"估算的pixel_width: {estimated_pixel_width:.1f}")
    
    return warped_image, estimated_pixel_width, src_pts


# ==============================================================================
# --- 阈值化处理接口函数 ---
# ==============================================================================

def apply_threshold_processing(frame, threshold=None):
    """
    统一的阈值化处理接口函数

    Args:
        frame: 输入图像
        threshold: 阈值，如果为None则使用默认值

    Returns:
        处理后的二进制图像（BGR格式）
    """
    if frame is None:
        return None

    # 使用指定阈值或默认阈值
    thresh_val = threshold if threshold is not None else DEFAULT_THRESHOLD

    # 转换为灰度图
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 1. 先进行高斯模糊，减少噪声
    blurred = cv2.GaussianBlur(gray, GAUSSIAN_KERNEL_SIZE, 0)

    # 2. 应用固定阈值
    _, binary = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY)

    # 3. 转换回BGR格式以便显示
    binary_bgr = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

    return binary_bgr


def apply_threshold_processing_gray(frame, threshold=None):
    """
    统一的阈值化处理接口函数（返回灰度图）

    Args:
        frame: 输入图像
        threshold: 阈值，如果为None则使用默认值

    Returns:
        处理后的二进制图像（灰度格式）
    """
    if frame is None:
        return None

    # 使用指定阈值或默认阈值
    thresh_val = threshold if threshold is not None else DEFAULT_THRESHOLD

    # 转换为灰度图
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 1. 先进行高斯模糊，减少噪声
    blurred = cv2.GaussianBlur(gray, GAUSSIAN_KERNEL_SIZE, 0)

    # 2. 应用固定阈值
    _, binary = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY)

    return binary
