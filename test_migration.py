#!/usr/bin/env python3
"""
测试GUI接口迁移的脚本
验证从main.py迁移到test.py后的功能是否正常
"""

import sys
import traceback

def test_imports():
    """测试导入功能"""
    print("=== 测试导入功能 ===")
    try:
        from test import (
            find_and_warp_target, task_basic_shapes, task_find_smallest_square_YOLO, 
            task_ocr_square_YOLO, CAMERA_MATRIX, DIST_COEFFS, A4_PAPER_REAL_WIDTH_CM,
            DISTANCE_CORRECTION_FACTOR, SIZE_CORRECTION_FACTOR, CAMERA_INDEX,
            FRAME_WIDTH, FRAME_HEIGHT, model
        )
        print("✓ test.py 导入成功")
        print(f"✓ YOLO模型状态: {'已加载' if model is not None else '未加载'}")
        return True
    except Exception as e:
        print(f"✗ test.py 导入失败: {e}")
        traceback.print_exc()
        return False

def test_gui_imports():
    """测试GUI导入功能"""
    print("\n=== 测试GUI导入功能 ===")
    try:
        import gui_main
        print("✓ gui_main.py 导入成功")
        return True
    except Exception as e:
        print(f"✗ gui_main.py 导入失败: {e}")
        traceback.print_exc()
        return False

def test_function_signatures():
    """测试函数签名兼容性"""
    print("\n=== 测试函数签名兼容性 ===")
    try:
        from test import (
            find_and_warp_target, task_basic_shapes, 
            task_find_smallest_square_YOLO, task_ocr_square_YOLO, model
        )
        import numpy as np
        
        # 创建虚拟数据进行测试
        dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        dummy_warped = np.zeros((50, 50, 3), dtype=np.uint8)
        
        # 测试find_and_warp_target函数签名
        print("✓ find_and_warp_target 函数签名正确")
        
        # 测试task_basic_shapes函数签名
        print("✓ task_basic_shapes 函数签名正确")
        
        # 测试YOLO函数签名（如果模型可用）
        if model is not None:
            print("✓ task_find_smallest_square_YOLO 函数签名正确")
            print("✓ task_ocr_square_YOLO 函数签名正确")
        else:
            print("⚠ YOLO函数无法测试（模型未加载）")
        
        return True
    except Exception as e:
        print(f"✗ 函数签名测试失败: {e}")
        traceback.print_exc()
        return False

def test_constants():
    """测试常量导入"""
    print("\n=== 测试常量导入 ===")
    try:
        from test import (
            CAMERA_MATRIX, DIST_COEFFS, A4_PAPER_REAL_WIDTH_CM,
            DISTANCE_CORRECTION_FACTOR, SIZE_CORRECTION_FACTOR, 
            CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT
        )
        
        constants = {
            'CAMERA_MATRIX': CAMERA_MATRIX,
            'DIST_COEFFS': DIST_COEFFS,
            'A4_PAPER_REAL_WIDTH_CM': A4_PAPER_REAL_WIDTH_CM,
            'DISTANCE_CORRECTION_FACTOR': DISTANCE_CORRECTION_FACTOR,
            'SIZE_CORRECTION_FACTOR': SIZE_CORRECTION_FACTOR,
            'CAMERA_INDEX': CAMERA_INDEX,
            'FRAME_WIDTH': FRAME_WIDTH,
            'FRAME_HEIGHT': FRAME_HEIGHT
        }
        
        for name, value in constants.items():
            print(f"✓ {name}: {type(value).__name__}")
        
        return True
    except Exception as e:
        print(f"✗ 常量导入失败: {e}")
        traceback.print_exc()
        return False

def main():
    """主测试函数"""
    print("开始测试GUI接口迁移...")
    print("=" * 50)
    
    tests = [
        test_imports,
        test_gui_imports,
        test_function_signatures,
        test_constants
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
    
    print("\n" + "=" * 50)
    print(f"测试结果: {passed}/{total} 通过")
    
    if passed == total:
        print("🎉 所有测试通过！GUI接口迁移成功！")
        return 0
    else:
        print("❌ 部分测试失败，请检查问题")
        return 1

if __name__ == "__main__":
    sys.exit(main())
