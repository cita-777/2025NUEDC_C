#!/usr/bin/env python3
"""
图像处理工具模块
统一管理阈值化处理、图像预处理等功能，消除重复代码
包含数字识别专用的距离自适应预处理功能
"""

import cv2
import numpy as np
from typing import Optional, Tuple, Dict, Any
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
        self.threshold_step = 1.0
        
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


# ==============================================================================
# --- 数字识别专用预处理器 ---
# ==============================================================================

class DigitRecognitionPreprocessor:
    """
    数字识别专用的距离自适应预处理器
    针对不同拍摄距离优化图像质量，提高数字识别准确率
    """

    def __init__(self):
        """初始化预处理器"""
        # 距离分类阈值（基于正方形像素大小）
        self.distance_thresholds = {
            'very_close': 150,    # 非常近距离：正方形边长 > 150px
            'close': 100,         # 近距离：正方形边长 100-150px
            'medium': 60,         # 中距离：正方形边长 60-100px
            'far': 30,            # 远距离：正方形边长 30-60px
            'very_far': 0         # 极远距离：正方形边长 < 30px
        }

        # 标准输入尺寸（数字识别模型的最优输入尺寸）
        self.standard_input_size = (64, 64)

    def classify_distance(self, square_size_px: float) -> str:
        """
        根据正方形像素大小分类拍摄距离

        Args:
            square_size_px: 正方形边长（像素）

        Returns:
            距离分类：'very_close', 'close', 'medium', 'far', 'very_far'
        """
        if square_size_px > self.distance_thresholds['very_close']:
            return 'very_close'
        elif square_size_px > self.distance_thresholds['close']:
            return 'close'
        elif square_size_px > self.distance_thresholds['medium']:
            return 'medium'
        elif square_size_px > self.distance_thresholds['far']:
            return 'far'
        else:
            return 'very_far'

    def enhance_contrast_adaptive(self, image: np.ndarray, distance_category: str) -> np.ndarray:
        """
        距离自适应的对比度增强

        Args:
            image: 输入图像
            distance_category: 距离分类

        Returns:
            对比度增强后的图像
        """
        if len(image.shape) == 3:
            # 转换为灰度图进行处理
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        if distance_category in ['far', 'very_far']:
            # 远距离：使用CLAHE增强对比度
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
            enhanced = clahe.apply(gray)
        elif distance_category in ['medium']:
            # 中距离：适度CLAHE
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
        else:
            # 近距离：轻微增强或不处理
            clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)

        # 如果原图是彩色，转换回彩色
        if len(image.shape) == 3:
            enhanced = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

        return enhanced

    def apply_sharpening(self, image: np.ndarray, distance_category: str) -> np.ndarray:
        """
        距离自适应的锐化处理

        Args:
            image: 输入图像
            distance_category: 距离分类

        Returns:
            锐化后的图像
        """
        if distance_category in ['far', 'very_far']:
            # 远距离：强锐化
            kernel = np.array([[-1, -1, -1],
                              [-1,  9, -1],
                              [-1, -1, -1]], dtype=np.float32)
            sharpened = cv2.filter2D(image, -1, kernel)
            # 混合原图和锐化图像
            result = cv2.addWeighted(image, 0.3, sharpened, 0.7, 0)
        elif distance_category == 'medium':
            # 中距离：中等锐化
            kernel = np.array([[-0.5, -0.5, -0.5],
                              [-0.5,  5.0, -0.5],
                              [-0.5, -0.5, -0.5]], dtype=np.float32)
            sharpened = cv2.filter2D(image, -1, kernel)
            result = cv2.addWeighted(image, 0.5, sharpened, 0.5, 0)
        else:
            # 近距离：轻微锐化或不处理
            kernel = np.array([[0, -0.25, 0],
                              [-0.25, 2.0, -0.25],
                              [0, -0.25, 0]], dtype=np.float32)
            sharpened = cv2.filter2D(image, -1, kernel)
            result = cv2.addWeighted(image, 0.8, sharpened, 0.2, 0)

        return np.clip(result, 0, 255).astype(np.uint8)

    def apply_denoising(self, image: np.ndarray, distance_category: str) -> np.ndarray:
        """
        距离自适应的去噪处理

        Args:
            image: 输入图像
            distance_category: 距离分类

        Returns:
            去噪后的图像
        """
        if distance_category in ['far', 'very_far']:
            # 远距离：强去噪
            if len(image.shape) == 3:
                denoised = cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
            else:
                denoised = cv2.fastNlMeansDenoising(image, None, 10, 7, 21)
        elif distance_category == 'medium':
            # 中距离：中等去噪
            if len(image.shape) == 3:
                denoised = cv2.fastNlMeansDenoisingColored(image, None, 6, 6, 7, 21)
            else:
                denoised = cv2.fastNlMeansDenoising(image, None, 6, 7, 21)
        else:
            # 近距离：轻微去噪
            if len(image.shape) == 3:
                denoised = cv2.fastNlMeansDenoisingColored(image, None, 3, 3, 7, 21)
            else:
                denoised = cv2.fastNlMeansDenoising(image, None, 3, 7, 21)

        return denoised

    def normalize_brightness(self, image: np.ndarray, distance_category: str) -> np.ndarray:
        """
        距离自适应的亮度归一化

        Args:
            image: 输入图像
            distance_category: 距离分类

        Returns:
            亮度归一化后的图像
        """
        if len(image.shape) == 3:
            # 转换为HSV进行亮度调整
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            h, s, v = cv2.split(hsv)
        else:
            v = image.copy()

        if distance_category in ['far', 'very_far']:
            # 远距离：增强亮度和对比度
            # 使用直方图均衡化
            v_eq = cv2.equalizeHist(v)
            # 混合原始和均衡化的结果
            v = cv2.addWeighted(v, 0.3, v_eq, 0.7, 0)
        elif distance_category == 'medium':
            # 中距离：适度调整
            v_eq = cv2.equalizeHist(v)
            v = cv2.addWeighted(v, 0.6, v_eq, 0.4, 0)
        else:
            # 近距离：轻微调整
            v_eq = cv2.equalizeHist(v)
            v = cv2.addWeighted(v, 0.8, v_eq, 0.2, 0)

        if len(image.shape) == 3:
            # 重新组合HSV并转换回BGR
            hsv_enhanced = cv2.merge([h, s, v])
            result = cv2.cvtColor(hsv_enhanced, cv2.COLOR_HSV2BGR)
        else:
            result = v

        return result

    def apply_edge_enhancement(self, image: np.ndarray, distance_category: str) -> np.ndarray:
        """
        距离自适应的边缘增强

        Args:
            image: 输入图像
            distance_category: 距离分类

        Returns:
            边缘增强后的图像
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        if distance_category in ['far', 'very_far']:
            # 远距离：强边缘增强
            # 使用Sobel算子检测边缘
            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            sobel = np.sqrt(sobelx**2 + sobely**2)
            sobel = np.clip(sobel, 0, 255).astype(np.uint8)

            # 将边缘信息添加到原图
            if len(image.shape) == 3:
                enhanced = image.copy()
                for i in range(3):
                    enhanced[:, :, i] = cv2.addWeighted(enhanced[:, :, i], 0.7, sobel, 0.3, 0)
            else:
                enhanced = cv2.addWeighted(gray, 0.7, sobel, 0.3, 0)
        elif distance_category == 'medium':
            # 中距离：中等边缘增强
            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            sobel = np.sqrt(sobelx**2 + sobely**2)
            sobel = np.clip(sobel, 0, 255).astype(np.uint8)

            if len(image.shape) == 3:
                enhanced = image.copy()
                for i in range(3):
                    enhanced[:, :, i] = cv2.addWeighted(enhanced[:, :, i], 0.8, sobel, 0.2, 0)
            else:
                enhanced = cv2.addWeighted(gray, 0.8, sobel, 0.2, 0)
        else:
            # 近距离：轻微边缘增强
            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            sobel = np.sqrt(sobelx**2 + sobely**2)
            sobel = np.clip(sobel, 0, 255).astype(np.uint8)

            if len(image.shape) == 3:
                enhanced = image.copy()
                for i in range(3):
                    enhanced[:, :, i] = cv2.addWeighted(enhanced[:, :, i], 0.9, sobel, 0.1, 0)
            else:
                enhanced = cv2.addWeighted(gray, 0.9, sobel, 0.1, 0)

        return enhanced.astype(np.uint8)

    def resize_with_quality(self, image: np.ndarray, target_size: Tuple[int, int],
                           distance_category: str) -> np.ndarray:
        """
        高质量的图像尺寸调整

        Args:
            image: 输入图像
            target_size: 目标尺寸 (width, height)
            distance_category: 距离分类

        Returns:
            调整尺寸后的图像
        """
        if distance_category in ['far', 'very_far']:
            # 远距离：使用高质量插值
            interpolation = cv2.INTER_CUBIC
        elif distance_category == 'medium':
            # 中距离：使用标准插值
            interpolation = cv2.INTER_LINEAR
        else:
            # 近距离：使用快速插值
            interpolation = cv2.INTER_LINEAR

        # 如果需要放大，先进行超分辨率处理（对于远距离小图像）
        if distance_category in ['far', 'very_far']:
            current_size = min(image.shape[:2])
            target_min_size = min(target_size)

            if current_size < target_min_size:
                # 需要放大，先使用双三次插值放大到中间尺寸
                scale_factor = target_min_size / current_size
                if scale_factor > 2:
                    # 分步放大，避免过度插值
                    intermediate_size = (int(image.shape[1] * 2), int(image.shape[0] * 2))
                    image = cv2.resize(image, intermediate_size, interpolation=cv2.INTER_CUBIC)

        # 最终调整到目标尺寸
        resized = cv2.resize(image, target_size, interpolation=interpolation)
        return resized

    def preprocess_for_digit_recognition(self, roi_image: np.ndarray, square_size_px: float,
                                       target_size: Optional[Tuple[int, int]] = None,
                                       enable_debug: bool = False) -> Dict[str, Any]:
        """
        数字识别专用的完整预处理流程

        Args:
            roi_image: 正方形ROI图像
            square_size_px: 正方形边长（像素）
            target_size: 目标输出尺寸，默认为(64, 64)
            enable_debug: 是否启用调试模式，返回中间处理结果

        Returns:
            包含处理结果的字典：
            {
                'processed_image': 最终处理后的图像,
                'distance_category': 距离分类,
                'processing_steps': 处理步骤信息（调试模式下）
            }
        """
        if target_size is None:
            target_size = self.standard_input_size

        # 1. 距离分类
        distance_category = self.classify_distance(square_size_px)

        # 初始化结果字典
        result = {
            'distance_category': distance_category,
            'original_size': roi_image.shape[:2],
            'target_size': target_size
        }

        if enable_debug:
            result['processing_steps'] = []
            result['intermediate_images'] = {}
            result['intermediate_images']['original'] = roi_image.copy()

        # 2. 预处理流程
        processed = roi_image.copy()

        # 步骤1：去噪（特别是远距离图像）
        if distance_category in ['far', 'very_far']:
            processed = self.apply_denoising(processed, distance_category)
            if enable_debug:
                result['processing_steps'].append('去噪处理')
                result['intermediate_images']['denoised'] = processed.copy()

        # 步骤2：亮度归一化
        processed = self.normalize_brightness(processed, distance_category)
        if enable_debug:
            result['processing_steps'].append('亮度归一化')
            result['intermediate_images']['brightness_normalized'] = processed.copy()

        # 步骤3：对比度增强
        processed = self.enhance_contrast_adaptive(processed, distance_category)
        if enable_debug:
            result['processing_steps'].append('对比度增强')
            result['intermediate_images']['contrast_enhanced'] = processed.copy()

        # 步骤4：锐化处理
        processed = self.apply_sharpening(processed, distance_category)
        if enable_debug:
            result['processing_steps'].append('锐化处理')
            result['intermediate_images']['sharpened'] = processed.copy()

        # 步骤5：边缘增强（主要针对远距离）
        if distance_category in ['far', 'very_far', 'medium']:
            processed = self.apply_edge_enhancement(processed, distance_category)
            if enable_debug:
                result['processing_steps'].append('边缘增强')
                result['intermediate_images']['edge_enhanced'] = processed.copy()

        # 步骤6：高质量尺寸调整
        processed = self.resize_with_quality(processed, target_size, distance_category)
        if enable_debug:
            result['processing_steps'].append(f'尺寸调整到{target_size}')
            result['intermediate_images']['resized'] = processed.copy()

        # 步骤7：最终标准化（确保像素值在合理范围内）
        processed = np.clip(processed, 0, 255).astype(np.uint8)

        result['processed_image'] = processed

        if enable_debug:
            result['processing_info'] = {
                'distance_category': distance_category,
                'original_square_size': square_size_px,
                'processing_steps_count': len(result['processing_steps']),
                'final_image_shape': processed.shape
            }

        return result

    def batch_preprocess_squares(self, squares_data: list, target_size: Optional[Tuple[int, int]] = None,
                                enable_debug: bool = False) -> list:
        """
        批量预处理多个正方形ROI

        Args:
            squares_data: 正方形数据列表，每个元素包含 {'roi_image': image, 'size_px': float}
            target_size: 目标输出尺寸
            enable_debug: 是否启用调试模式

        Returns:
            预处理结果列表
        """
        results = []

        for i, square_data in enumerate(squares_data):
            roi_image = square_data['roi_image']
            size_px = square_data['size_px']

            # 预处理单个正方形
            processed_result = self.preprocess_for_digit_recognition(
                roi_image, size_px, target_size, enable_debug
            )

            # 添加索引信息
            processed_result['square_index'] = i
            results.append(processed_result)

        return results


# ==============================================================================
# --- 便捷接口函数 ---
# ==============================================================================

# 全局数字识别预处理器实例
_global_digit_preprocessor = None


def get_digit_preprocessor() -> DigitRecognitionPreprocessor:
    """
    获取全局数字识别预处理器实例

    Returns:
        DigitRecognitionPreprocessor: 全局预处理器
    """
    global _global_digit_preprocessor
    if _global_digit_preprocessor is None:
        _global_digit_preprocessor = DigitRecognitionPreprocessor()
    return _global_digit_preprocessor


def preprocess_digit_roi(roi_image: np.ndarray, square_size_px: float,
                        target_size: Optional[Tuple[int, int]] = None,
                        enable_debug: bool = False) -> Dict[str, Any]:
    """
    便捷函数：预处理数字识别ROI

    Args:
        roi_image: 正方形ROI图像
        square_size_px: 正方形边长（像素）
        target_size: 目标输出尺寸，默认为(64, 64)
        enable_debug: 是否启用调试模式

    Returns:
        预处理结果字典
    """
    preprocessor = get_digit_preprocessor()
    return preprocessor.preprocess_for_digit_recognition(
        roi_image, square_size_px, target_size, enable_debug
    )


def get_distance_category(square_size_px: float) -> str:
    """
    便捷函数：获取距离分类

    Args:
        square_size_px: 正方形边长（像素）

    Returns:
        距离分类字符串
    """
    preprocessor = get_digit_preprocessor()
    return preprocessor.classify_distance(square_size_px)


def create_preprocessing_debug_display(preprocessing_result: Dict[str, Any]) -> Optional[np.ndarray]:
    """
    创建预处理过程的调试显示图像

    Args:
        preprocessing_result: 预处理结果字典（需要enable_debug=True）

    Returns:
        调试显示图像，如果没有调试信息则返回None
    """
    if 'intermediate_images' not in preprocessing_result:
        return None

    intermediate_images = preprocessing_result['intermediate_images']
    steps = preprocessing_result.get('processing_steps', [])

    # 计算布局
    num_images = len(intermediate_images)
    if num_images == 0:
        return None

    # 每行最多4张图片
    cols = min(4, num_images)
    rows = (num_images + cols - 1) // cols

    # 图片尺寸（统一调整为150x150便于显示）
    img_size = 150
    margin = 10

    # 计算总尺寸
    total_width = cols * img_size + (cols + 1) * margin
    total_height = rows * img_size + (rows + 1) * margin + 50  # 额外50像素用于标题

    # 创建白色背景
    debug_image = np.ones((total_height, total_width, 3), dtype=np.uint8) * 255

    # 添加标题
    distance_cat = preprocessing_result.get('distance_category', 'unknown')
    title = f"Digit Recognition Preprocessing - Distance: {distance_cat}"
    cv2.putText(debug_image, title, (margin, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    # 放置各个处理步骤的图像
    image_names = list(intermediate_images.keys())
    for i, img_name in enumerate(image_names):
        row = i // cols
        col = i % cols

        y_start = 50 + row * (img_size + margin) + margin
        x_start = col * (img_size + margin) + margin

        # 获取图像并调整尺寸
        img = intermediate_images[img_name]
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        img_resized = cv2.resize(img, (img_size, img_size))

        # 放置图像
        debug_image[y_start:y_start+img_size, x_start:x_start+img_size] = img_resized

        # 添加标签
        label = img_name.replace('_', ' ').title()
        cv2.putText(debug_image, label, (x_start, y_start - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)

    return debug_image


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

    # 测试数字识别预处理器
    print("\n测试数字识别预处理器...")
    digit_preprocessor = DigitRecognitionPreprocessor()

    # 测试距离分类
    test_sizes = [200, 120, 80, 45, 20]
    for size in test_sizes:
        category = digit_preprocessor.classify_distance(size)
        print(f"正方形大小 {size}px -> 距离分类: {category}")

    print("测试完成")
