#!/usr/bin/env python3
"""
测试数字识别预处理功能
验证距离自适应预处理是否正常工作
"""

import cv2
import numpy as np
import os
from image_processing import (
    DigitRecognitionPreprocessor, 
    preprocess_digit_roi, 
    get_distance_category,
    create_preprocessing_debug_display
)

def test_distance_classification():
    """测试距离分类功能"""
    print("=== 测试距离分类功能 ===")
    
    preprocessor = DigitRecognitionPreprocessor()
    
    test_cases = [
        (200, 'very_close'),
        (120, 'close'),
        (80, 'medium'),
        (45, 'far'),
        (20, 'very_far')
    ]
    
    for size, expected in test_cases:
        result = preprocessor.classify_distance(size)
        status = "✅" if result == expected else "❌"
        print(f"{status} 正方形大小 {size}px -> 分类: {result} (期望: {expected})")

def test_preprocessing_pipeline():
    """测试预处理流程"""
    print("\n=== 测试预处理流程 ===")
    
    # 创建测试图像（模拟不同距离的数字图像）
    test_images = []
    
    # 远距离图像（小且模糊）
    far_image = np.random.randint(50, 200, (30, 30, 3), dtype=np.uint8)
    # 添加一些噪声
    noise = np.random.randint(-20, 20, far_image.shape, dtype=np.int16)
    far_image = np.clip(far_image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    test_images.append(('far', far_image, 40))
    
    # 中距离图像
    medium_image = np.random.randint(80, 180, (80, 80, 3), dtype=np.uint8)
    test_images.append(('medium', medium_image, 80))
    
    # 近距离图像（大且清晰）
    close_image = np.random.randint(100, 200, (150, 150, 3), dtype=np.uint8)
    test_images.append(('close', close_image, 150))
    
    for distance_type, image, size_px in test_images:
        print(f"\n--- 测试 {distance_type} 距离图像 (尺寸: {size_px}px) ---")
        
        # 执行预处理
        result = preprocess_digit_roi(
            image, 
            size_px, 
            target_size=(64, 64),
            enable_debug=True
        )
        
        print(f"距离分类: {result['distance_category']}")
        print(f"处理步骤: {result.get('processing_steps', [])}")
        print(f"最终图像尺寸: {result['processed_image'].shape}")
        
        # 保存结果图像
        output_dir = "preprocessing_test_results"
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存原始图像
        cv2.imwrite(f"{output_dir}/{distance_type}_original.jpg", image)
        
        # 保存处理后图像
        cv2.imwrite(f"{output_dir}/{distance_type}_processed.jpg", result['processed_image'])
        
        # 如果有中间步骤，创建调试显示
        if 'intermediate_images' in result:
            debug_display = create_preprocessing_debug_display(result)
            if debug_display is not None:
                cv2.imwrite(f"{output_dir}/{distance_type}_debug_steps.jpg", debug_display)
        
        print(f"结果已保存到 {output_dir}/")

def test_batch_processing():
    """测试批量处理功能"""
    print("\n=== 测试批量处理功能 ===")
    
    from image_processing import get_digit_preprocessor
    
    preprocessor = get_digit_preprocessor()
    
    # 创建多个测试正方形
    squares_data = []
    for i, (size, distance_type) in enumerate([(25, 'very_far'), (60, 'medium'), (120, 'close')]):
        # 创建测试图像
        test_image = np.random.randint(50, 200, (size, size, 3), dtype=np.uint8)
        squares_data.append({
            'roi_image': test_image,
            'size_px': float(size)
        })
    
    # 批量处理
    results = preprocessor.batch_preprocess_squares(squares_data, enable_debug=False)
    
    print(f"批量处理了 {len(results)} 个正方形:")
    for i, result in enumerate(results):
        print(f"  正方形 {i+1}: 距离分类 {result['distance_category']}, "
              f"输出尺寸 {result['processed_image'].shape}")

def test_convenience_functions():
    """测试便捷函数"""
    print("\n=== 测试便捷函数 ===")
    
    # 测试距离分类便捷函数
    test_size = 75
    category = get_distance_category(test_size)
    print(f"便捷函数: {test_size}px -> {category}")
    
    # 测试预处理便捷函数
    test_image = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
    result = preprocess_digit_roi(test_image, 50.0)
    print(f"便捷预处理: 输入 {test_image.shape} -> 输出 {result['processed_image'].shape}")

if __name__ == "__main__":
    print("🔧 开始测试数字识别预处理功能\n")
    
    try:
        test_distance_classification()
        test_preprocessing_pipeline()
        test_batch_processing()
        test_convenience_functions()
        
        print("\n✅ 所有测试完成！")
        print("📁 检查 'preprocessing_test_results' 文件夹查看处理结果")
        
    except Exception as e:
        print(f"\n❌ 测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
