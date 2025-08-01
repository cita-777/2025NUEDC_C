#!/usr/bin/env python3
"""
INA219高精度驱动程序测试脚本
"""

import sys
import os
import time
import json
from datetime import datetime

# 添加INA219模块路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'INA219'))

try:
    from ina219_driver import HighPrecisionINA219
except ImportError as e:
    print(f"导入驱动程序失败: {e}")
    print("请确保已安装pi-ina219库: sudo pip3 install pi-ina219")
    sys.exit(1)


def test_basic_functionality():
    """测试基本功能"""
    print("=== 基本功能测试 ===")
    
    try:
        # 初始化传感器
        sensor = HighPrecisionINA219()
        print("✓ 传感器初始化成功")
        
        # 获取传感器信息
        info = sensor.get_sensor_info()
        print("✓ 传感器信息获取成功")
        print(f"  分流电阻: {info['shunt_resistance_ohms']}Ω")
        print(f"  最大电流: {info['max_expected_amps']}A")
        print(f"  I2C地址: {info['i2c_address']}")
        
        # 单次读数测试
        reading = sensor.get_single_reading()
        print("✓ 单次读数测试成功")
        
        if 'error' in reading:
            print(f"  错误: {reading['message']}")
        else:
            print(f"  电流: {reading['current_a']:.4f}A")
            print(f"  电压: {reading['bus_voltage_v']:.4f}V")
            print(f"  功率: {reading['power_w']:.4f}W")
            print(f"  状态: {reading['status']}")
        
        return True
        
    except Exception as e:
        print(f"✗ 基本功能测试失败: {e}")
        return False


def test_continuous_monitoring(duration=10):
    """测试连续监控功能"""
    print(f"\n=== 连续监控测试 ({duration}秒) ===")
    
    try:
        sensor = HighPrecisionINA219()
        
        # 数据收集
        collected_data = []
        
        def data_collector(measurements):
            """数据收集回调函数"""
            collected_data.append(measurements)
            if 'error' not in measurements:
                print(f"采样 #{measurements['sample_count']}: "
                      f"{measurements['current_a']:.4f}A, "
                      f"{measurements['status']}")
        
        # 开始监控
        sensor.continuous_monitoring(duration=duration, callback=data_collector)
        
        print(f"✓ 连续监控测试完成，收集了 {len(collected_data)} 个数据点")
        
        # 简单统计
        if collected_data:
            valid_data = [d for d in collected_data if 'error' not in d]
            if valid_data:
                currents = [d['current_a'] for d in valid_data]
                avg_current = sum(currents) / len(currents)
                max_current = max(currents)
                min_current = min(currents)
                
                print(f"  平均电流: {avg_current:.4f}A")
                print(f"  最大电流: {max_current:.4f}A")
                print(f"  最小电流: {min_current:.4f}A")
        
        return True
        
    except Exception as e:
        print(f"✗ 连续监控测试失败: {e}")
        return False


def test_power_management():
    """测试电源管理功能"""
    print("\n=== 电源管理测试 ===")
    
    try:
        sensor = HighPrecisionINA219()
        
        # 正常读数
        reading1 = sensor.get_single_reading()
        print("✓ 正常模式读数成功")
        
        # 进入睡眠模式
        sensor.sleep()
        print("✓ 进入睡眠模式")
        time.sleep(1)
        
        # 唤醒
        sensor.wake()
        print("✓ 从睡眠模式唤醒")
        time.sleep(0.5)
        
        # 唤醒后读数
        reading2 = sensor.get_single_reading()
        print("✓ 唤醒后读数成功")
        
        return True
        
    except Exception as e:
        print(f"✗ 电源管理测试失败: {e}")
        return False


def save_test_data(duration=30):
    """保存测试数据到文件"""
    print(f"\n=== 数据记录测试 ({duration}秒) ===")
    
    try:
        sensor = HighPrecisionINA219()
        
        # 准备数据文件
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"ina219_test_data_{timestamp}.json"
        
        collected_data = []
        
        def data_saver(measurements):
            """数据保存回调函数"""
            collected_data.append(measurements)
            if measurements.get('sample_count', 0) % 5 == 0:  # 每5次采样显示一次
                if 'error' not in measurements:
                    print(f"记录中... 采样 #{measurements['sample_count']}: "
                          f"{measurements['current_a']:.4f}A")
        
        print(f"开始记录数据到文件: {filename}")
        sensor.continuous_monitoring(duration=duration, callback=data_saver)
        
        # 保存数据
        test_info = {
            'test_info': {
                'timestamp': timestamp,
                'duration_seconds': duration,
                'sensor_config': sensor.get_sensor_info(),
                'total_samples': len(collected_data)
            },
            'measurements': collected_data
        }
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(test_info, f, indent=2, ensure_ascii=False)
        
        print(f"✓ 数据已保存到 {filename}")
        print(f"  总采样数: {len(collected_data)}")
        
        return True
        
    except Exception as e:
        print(f"✗ 数据记录测试失败: {e}")
        return False


def main():
    """主测试函数"""
    print("INA219高精度驱动程序测试")
    print("=" * 50)
    
    # 检查硬件连接
    print("请确保:")
    print("1. INA219传感器已正确连接到I2C总线")
    print("2. 使用44mΩ分流电阻")
    print("3. 供电电压为5V")
    print("4. 已安装pi-ina219库")
    
    response = input("\n硬件准备就绪? (y/N): ").strip().lower()
    if response != 'y':
        print("请准备好硬件后再运行测试")
        return
    
    # 运行测试
    tests = [
        ("基本功能", test_basic_functionality),
        ("连续监控", lambda: test_continuous_monitoring(10)),
        ("电源管理", test_power_management),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        if test_func():
            passed += 1
        time.sleep(1)
    
    # 可选的长时间数据记录测试
    print(f"\n{'='*50}")
    print(f"基础测试完成: {passed}/{total} 通过")
    
    if passed == total:
        response = input("\n是否进行30秒数据记录测试? (y/N): ").strip().lower()
        if response == 'y':
            save_test_data(30)
    
    print("\n测试完成!")


if __name__ == "__main__":
    main()
