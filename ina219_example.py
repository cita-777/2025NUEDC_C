#!/usr/bin/env python3
"""
INA219高精度驱动程序使用示例
演示各种使用场景和功能
"""

import sys
import os
import time
import json
import csv
from datetime import datetime

# 添加INA219模块路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'INA219'))

try:
    from ina219_driver import HighPrecisionINA219
except ImportError as e:
    print(f"导入驱动程序失败: {e}")
    print("请确保已安装pi-ina219库: sudo pip3 install pi-ina219")
    sys.exit(1)


def example_basic_usage():
    """基本使用示例"""
    print("=== 基本使用示例 ===")
    
    # 初始化传感器
    sensor = HighPrecisionINA219()
    
    # 获取单次读数
    reading = sensor.get_single_reading()
    
    if 'error' in reading:
        print(f"读取错误: {reading['message']}")
        return
    
    print(f"当前时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"供电电压: {reading['supply_voltage_v']:.4f} V")
    print(f"负载电压: {reading['bus_voltage_v']:.4f} V")
    print(f"电流: {reading['current_a']:.4f} A")
    print(f"功率: {reading['power_w']:.4f} W")
    print(f"设备状态: {reading['status']}")
    print(f"效率: {reading['efficiency_percent']:.2f}%")


def example_continuous_monitoring():
    """连续监控示例"""
    print("\n=== 连续监控示例 ===")
    print("监控10秒，每0.5秒采样一次")
    
    sensor = HighPrecisionINA219()
    
    def custom_callback(measurements):
        """自定义回调函数"""
        if 'error' in measurements:
            print(f"[错误] {measurements['message']}")
            return
        
        # 简化显示
        print(f"[{measurements['sample_count']:2d}] "
              f"{measurements['current_a']:6.4f}A "
              f"{measurements['power_w']:6.4f}W "
              f"({measurements['status']})")
    
    print("采样  电流(A)   功率(W)   状态")
    print("-" * 35)
    
    sensor.continuous_monitoring(duration=10, callback=custom_callback)


def example_data_logging():
    """数据记录示例"""
    print("\n=== 数据记录示例 ===")
    
    sensor = HighPrecisionINA219()
    
    # 创建CSV文件
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_filename = f"power_log_{timestamp}.csv"
    
    print(f"记录数据到: {csv_filename}")
    print("记录15秒...")
    
    with open(csv_filename, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = [
            'timestamp', 'sample_count', 'current_a', 'voltage_v', 
            'power_w', 'status', 'efficiency_percent'
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        
        def csv_logger(measurements):
            """CSV记录回调函数"""
            if 'error' not in measurements:
                row = {
                    'timestamp': datetime.fromtimestamp(measurements['timestamp']).isoformat(),
                    'sample_count': measurements['sample_count'],
                    'current_a': measurements['current_a'],
                    'voltage_v': measurements['bus_voltage_v'],
                    'power_w': measurements['power_w'],
                    'status': measurements['status'],
                    'efficiency_percent': measurements['efficiency_percent']
                }
                writer.writerow(row)
                
                # 显示进度
                if measurements['sample_count'] % 5 == 0:
                    print(f"已记录 {measurements['sample_count']} 个数据点...")
        
        sensor.continuous_monitoring(duration=15, callback=csv_logger)
    
    print(f"数据已保存到: {csv_filename}")


def example_threshold_monitoring():
    """阈值监控示例"""
    print("\n=== 阈值监控示例 ===")
    print("监控电流变化，当超过阈值时发出警告")
    
    sensor = HighPrecisionINA219()
    
    # 自定义阈值
    WARNING_CURRENT = 1.8  # 警告阈值
    CRITICAL_CURRENT = 2.0  # 严重阈值
    
    def threshold_monitor(measurements):
        """阈值监控回调函数"""
        if 'error' in measurements:
            print(f"[错误] {measurements['message']}")
            return
        
        current = measurements['current_a']
        status = measurements['status']
        
        # 基本显示
        print(f"[{measurements['sample_count']:2d}] "
              f"电流: {current:6.4f}A "
              f"状态: {status:8s}", end="")
        
        # 阈值检查
        if current >= CRITICAL_CURRENT:
            print(" ⚠️  严重警告: 电流过高!")
        elif current >= WARNING_CURRENT:
            print(" ⚡ 警告: 电流较高")
        elif status == "OVERLOAD":
            print(" 🔥 过载!")
        else:
            print(" ✓ 正常")
    
    print("开始阈值监控 (20秒)...")
    print(f"警告阈值: {WARNING_CURRENT}A, 严重阈值: {CRITICAL_CURRENT}A")
    print("-" * 50)
    
    sensor.continuous_monitoring(duration=20, callback=threshold_monitor)


def example_power_efficiency_analysis():
    """功率效率分析示例"""
    print("\n=== 功率效率分析示例 ===")
    
    sensor = HighPrecisionINA219()
    
    # 数据收集
    data_points = []
    
    def efficiency_analyzer(measurements):
        """效率分析回调函数"""
        if 'error' not in measurements:
            data_points.append(measurements)
            
            # 实时显示
            eff = measurements['efficiency_percent']
            power = measurements['power_w']
            print(f"功率: {power:6.4f}W, 效率: {eff:5.2f}%")
    
    print("收集20秒数据进行效率分析...")
    sensor.continuous_monitoring(duration=20, callback=efficiency_analyzer)
    
    # 分析结果
    if data_points:
        efficiencies = [d['efficiency_percent'] for d in data_points]
        powers = [d['power_w'] for d in data_points]
        currents = [d['current_a'] for d in data_points]
        
        print(f"\n分析结果 (基于 {len(data_points)} 个数据点):")
        print(f"平均效率: {sum(efficiencies)/len(efficiencies):.2f}%")
        print(f"最高效率: {max(efficiencies):.2f}%")
        print(f"最低效率: {min(efficiencies):.2f}%")
        print(f"平均功率: {sum(powers)/len(powers):.4f}W")
        print(f"最大功率: {max(powers):.4f}W")
        print(f"平均电流: {sum(currents)/len(currents):.4f}A")
        print(f"最大电流: {max(currents):.4f}A")


def example_calibration():
    """校准示例"""
    print("\n=== 零点校准示例 ===")
    print("请确保传感器处于无负载状态")
    
    response = input("准备好进行校准? (y/N): ").strip().lower()
    if response != 'y':
        print("跳过校准")
        return
    
    sensor = HighPrecisionINA219()
    
    # 执行校准
    zero_offset = sensor.calibrate_zero(samples=20)
    
    print(f"校准完成!")
    print(f"零点偏移: {zero_offset:.6f}A")
    
    if abs(zero_offset) > 0.001:  # 1mA
        print("⚠️  警告: 零点偏移较大，可能需要检查硬件连接")
    else:
        print("✓ 零点偏移在正常范围内")


def main():
    """主函数"""
    print("INA219高精度驱动程序使用示例")
    print("=" * 50)
    print("硬件配置: 44mΩ分流电阻, 5V恒压供电")
    print("适用范围: 0.5A待机, 1-1.5A运行, 2.2A峰值")
    print()
    
    examples = [
        ("基本使用", example_basic_usage),
        ("连续监控", example_continuous_monitoring),
        ("数据记录", example_data_logging),
        ("阈值监控", example_threshold_monitoring),
        ("效率分析", example_power_efficiency_analysis),
        ("零点校准", example_calibration),
    ]
    
    print("可用示例:")
    for i, (name, _) in enumerate(examples, 1):
        print(f"{i}. {name}")
    print("0. 运行所有示例")
    
    try:
        choice = input("\n请选择示例 (0-6): ").strip()
        
        if choice == '0':
            # 运行所有示例
            for name, func in examples:
                print(f"\n{'='*20} {name} {'='*20}")
                func()
                time.sleep(2)
        elif choice.isdigit() and 1 <= int(choice) <= len(examples):
            # 运行选定示例
            name, func = examples[int(choice) - 1]
            print(f"\n{'='*20} {name} {'='*20}")
            func()
        else:
            print("无效选择")
            
    except KeyboardInterrupt:
        print("\n\n程序被用户中断")
    except Exception as e:
        print(f"\n运行错误: {e}")
    
    print("\n示例演示完成!")


if __name__ == "__main__":
    main()
