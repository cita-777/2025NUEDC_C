#!/usr/bin/env python3
"""
测试重构后的模块是否正常工作
"""

import sys
import numpy as np

def test_imports():
    """测试所有模块的导入"""
    print("测试模块导入...")
    
    try:
        # 测试摄像头管理器
        from camera_manager import CameraManager, create_camera_manager
        print("✓ camera_manager 导入成功")
        
        # 测试图像处理器
        from image_processing import ImageProcessor, get_image_processor
        print("✓ image_processing 导入成功")
        
        # 测试测量接口
        from measurement_interface import MeasurementInterface, get_measurement_interface
        print("✓ measurement_interface 导入成功")
        
        # 测试vision_core的新接口
        from vision_core import apply_threshold_processing, DEFAULT_THRESHOLD
        print("✓ vision_core 新接口导入成功")
        
        return True
        
    except ImportError as e:
        print(f"❌ 导入失败: {e}")
        return False

def test_image_processor():
    """测试图像处理器"""
    print("\n测试图像处理器...")
    
    try:
        from image_processing import ImageProcessor
        
        # 创建测试图像
        test_image = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
        
        # 创建处理器
        processor = ImageProcessor()
        print(f"初始阈值: {processor.get_threshold()}")
        
        # 测试阈值化
        binary_image = processor.apply_threshold(test_image)
        if binary_image is not None:
            print(f"✓ 阈值化成功，输出尺寸: {binary_image.shape}")
        else:
            print("❌ 阈值化失败")
            return False
        
        # 测试阈值调整
        old_threshold = processor.get_threshold()
        new_threshold = processor.increase_threshold()
        if new_threshold > old_threshold:
            print(f"✓ 阈值增加成功: {old_threshold} -> {new_threshold}")
        else:
            print("❌ 阈值增加失败")
            return False
        
        new_threshold = processor.decrease_threshold()
        if new_threshold < processor.get_threshold():
            print(f"✓ 阈值减少成功: {new_threshold}")
        else:
            print("❌ 阈值减少失败")
            return False
        
        # 测试尺寸调整
        resized = processor.resize_frame(test_image, (200, 150))
        if resized is not None and resized.shape[:2] == (150, 200):
            print(f"✓ 图像尺寸调整成功: {test_image.shape} -> {resized.shape}")
        else:
            print("❌ 图像尺寸调整失败")
            return False
        
        return True
        
    except Exception as e:
        print(f"❌ 图像处理器测试失败: {e}")
        return False

def test_measurement_interface():
    """测试测量接口"""
    print("\n测试测量接口...")
    
    try:
        from measurement_interface import MeasurementInterface
        
        interface = MeasurementInterface()
        
        # 测试支持的模式
        modes = interface.get_supported_modes()
        expected_modes = ['basic', 'smallest_square', 'ocr', 'rotation']
        
        if all(mode in modes for mode in expected_modes):
            print(f"✓ 支持的测量模式正确: {modes}")
        else:
            print(f"❌ 支持的测量模式不正确: {modes}")
            return False
        
        # 测试模式检查
        if interface.is_mode_supported('basic'):
            print("✓ 模式检查功能正常")
        else:
            print("❌ 模式检查功能异常")
            return False
        
        return True
        
    except Exception as e:
        print(f"❌ 测量接口测试失败: {e}")
        return False

def test_vision_core_interfaces():
    """测试vision_core的新接口"""
    print("\n测试vision_core新接口...")
    
    try:
        from vision_core import apply_threshold_processing, apply_threshold_processing_gray, DEFAULT_THRESHOLD
        
        # 创建测试图像
        test_image = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
        
        # 测试BGR输出的阈值化
        binary_bgr = apply_threshold_processing(test_image)
        if binary_bgr is not None and len(binary_bgr.shape) == 3:
            print(f"✓ BGR阈值化成功，输出尺寸: {binary_bgr.shape}")
        else:
            print("❌ BGR阈值化失败")
            return False
        
        # 测试灰度输出的阈值化
        binary_gray = apply_threshold_processing_gray(test_image)
        if binary_gray is not None and len(binary_gray.shape) == 2:
            print(f"✓ 灰度阈值化成功，输出尺寸: {binary_gray.shape}")
        else:
            print("❌ 灰度阈值化失败")
            return False
        
        # 测试自定义阈值
        custom_binary = apply_threshold_processing(test_image, threshold=100)
        if custom_binary is not None:
            print("✓ 自定义阈值处理成功")
        else:
            print("❌ 自定义阈值处理失败")
            return False
        
        print(f"✓ 默认阈值: {DEFAULT_THRESHOLD}")
        
        return True
        
    except Exception as e:
        print(f"❌ vision_core接口测试失败: {e}")
        return False

def test_camera_manager_basic():
    """测试摄像头管理器基本功能（不需要实际摄像头）"""
    print("\n测试摄像头管理器基本功能...")
    
    try:
        from camera_manager import CameraManager
        
        # 创建管理器（不尝试打开摄像头）
        manager = CameraManager()
        print("✓ 摄像头管理器创建成功")
        
        # 测试初始状态
        if not manager.is_opened:
            print("✓ 初始状态正确（未打开）")
        else:
            print("❌ 初始状态错误")
            return False
        
        # 测试获取信息（应该返回空字典）
        info = manager.get_camera_info()
        if isinstance(info, dict):
            print("✓ 获取摄像头信息接口正常")
        else:
            print("❌ 获取摄像头信息接口异常")
            return False
        
        return True
        
    except Exception as e:
        print(f"❌ 摄像头管理器测试失败: {e}")
        return False

def main():
    """主测试函数"""
    print("开始测试重构后的模块...")
    print("=" * 50)
    
    tests = [
        ("模块导入", test_imports),
        ("图像处理器", test_image_processor),
        ("测量接口", test_measurement_interface),
        ("vision_core新接口", test_vision_core_interfaces),
        ("摄像头管理器基本功能", test_camera_manager_basic),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        try:
            if test_func():
                print(f"✓ {test_name} 测试通过")
                passed += 1
            else:
                print(f"❌ {test_name} 测试失败")
        except Exception as e:
            print(f"❌ {test_name} 测试异常: {e}")
    
    print("=" * 50)
    print(f"测试结果: {passed}/{total} 通过")
    
    if passed == total:
        print("🎉 所有测试通过！重构成功！")
        return 0
    else:
        print("⚠ 部分测试失败，需要检查")
        return 1

if __name__ == "__main__":
    sys.exit(main())
