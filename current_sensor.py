"""
电流传感器API接口模块
用于检测直流稳压电源对测量装置整机的供电电流SI

实际使用时需要根据具体的硬件传感器进行实现
目前提供模拟接口用于开发测试
"""

import time
import random
import threading
from typing import Optional

class CurrentSensorAPI:
    """电流传感器API类"""
    
    def __init__(self, sensor_type: str = "ACS712", pin: Optional[int] = None):
        """
        初始化电流传感器
        
        Args:
            sensor_type: 传感器类型 (ACS712, INA219等)
            pin: 传感器连接的引脚号
        """
        self.sensor_type = sensor_type
        self.pin = pin
        self.is_connected = False
        self.calibration_factor = 1.0  # 校准因子
        self.offset = 0.0  # 零点偏移
        
        # 测量历史记录
        self.measurement_history = []
        self.max_history_size = 1000
        
        self.initialize_sensor()
        
    def initialize_sensor(self):
        """初始化传感器连接"""
        try:
            # TODO: 实际硬件初始化代码
            # 例如：初始化ADC、设置采样频率等
            print(f"正在初始化{self.sensor_type}电流传感器...")
            
            # 模拟初始化延时
            time.sleep(0.1)
            
            self.is_connected = True
            print("电流传感器初始化成功")
            
        except Exception as e:
            print(f"电流传感器初始化失败: {e}")
            self.is_connected = False
            
    def calibrate(self, known_current: float = 0.0):
        """
        校准传感器
        
        Args:
            known_current: 已知的实际电流值 (A)
        """
        if not self.is_connected:
            raise Exception("传感器未连接")
            
        # 采集多个样本进行校准
        samples = []
        for _ in range(10):
            raw_reading = self._read_raw_sensor()
            samples.append(raw_reading)
            time.sleep(0.01)
            
        avg_reading = sum(samples) / len(samples)
        
        # 计算校准参数
        if known_current == 0.0:
            # 零点校准
            self.offset = avg_reading
        else:
            # 满量程校准
            self.calibration_factor = known_current / (avg_reading - self.offset)
            
        print(f"传感器校准完成: offset={self.offset:.4f}, factor={self.calibration_factor:.4f}")
        
    def read_current(self) -> float:
        """
        读取当前电流值
        
        Returns:
            电流值 (A)
        """
        if not self.is_connected:
            return 0.0
            
        try:
            raw_value = self._read_raw_sensor()
            current = (raw_value - self.offset) * self.calibration_factor
            
            # 添加到历史记录
            timestamp = time.time()
            self.measurement_history.append((timestamp, current))
            
            # 限制历史记录大小
            if len(self.measurement_history) > self.max_history_size:
                self.measurement_history.pop(0)
                
            return max(0.0, current)  # 确保电流不为负
            
        except Exception as e:
            print(f"读取电流错误: {e}")
            return 0.0
            
    def _read_raw_sensor(self) -> float:
        """
        读取传感器原始值
        实际实现时需要根据具体硬件接口修改
        
        Returns:
            原始传感器读数
        """
        # TODO: 实际硬件读取代码
        # 例如：
        # if self.sensor_type == "ACS712":
        #     adc_value = read_adc(self.pin)
        #     voltage = adc_value * (5.0 / 1024)  # 假设10位ADC，5V参考电压
        #     return voltage
        # elif self.sensor_type == "INA219":
        #     return ina219.current()
        
        # 模拟传感器读数 - 基于真实系统的典型功耗模式
        base_current = 0.45  # 基础功耗 450mA
        
        # 模拟系统负载变化
        load_variation = random.uniform(-0.05, 0.15)  # ±50mA 到 +150mA 的负载变化
        
        # 添加测量噪声
        noise = random.gauss(0, 0.01)  # 10mA 标准差的高斯噪声
        
        # 模拟电源电压波动对测量的影响
        voltage_drift = random.uniform(-0.02, 0.02)
        
        simulated_current = base_current + load_variation + noise + voltage_drift
        
        return max(0.0, simulated_current)
        
    def get_measurement_stats(self) -> dict:
        """
        获取测量统计信息
        
        Returns:
            包含统计信息的字典
        """
        if not self.measurement_history:
            return {
                'count': 0,
                'avg_current': 0.0,
                'min_current': 0.0,
                'max_current': 0.0,
                'std_dev': 0.0
            }
            
        currents = [measurement[1] for measurement in self.measurement_history]
        
        avg_current = sum(currents) / len(currents)
        min_current = min(currents)
        max_current = max(currents)
        
        # 计算标准差
        variance = sum((x - avg_current) ** 2 for x in currents) / len(currents)
        std_dev = variance ** 0.5
        
        return {
            'count': len(currents),
            'avg_current': avg_current,
            'min_current': min_current,
            'max_current': max_current,
            'std_dev': std_dev
        }
        
    def is_sensor_connected(self) -> bool:
        """
        检查传感器连接状态
        
        Returns:
            True if connected, False otherwise
        """
        return self.is_connected
        
    def reset_max_power_tracking(self):
        """重置最大功率跟踪"""
        # 清除历史记录中的最大值跟踪
        pass
        
    def disconnect(self):
        """断开传感器连接"""
        self.is_connected = False
        print("电流传感器已断开")

# 全局传感器实例
_current_sensor = None

def initialize_current_sensor(sensor_type: str = "ACS712", pin: Optional[int] = None) -> CurrentSensorAPI:
    """
    初始化全局电流传感器实例
    
    Args:
        sensor_type: 传感器类型
        pin: 传感器引脚
        
    Returns:
        传感器实例
    """
    global _current_sensor
    _current_sensor = CurrentSensorAPI(sensor_type, pin)
    return _current_sensor

def get_current_sensor() -> Optional[CurrentSensorAPI]:
    """
    获取全局电流传感器实例
    
    Returns:
        传感器实例或None
    """
    return _current_sensor

# 便捷函数
def read_current() -> float:
    """
    读取当前电流值的便捷函数
    
    Returns:
        电流值 (A)
    """
    sensor = get_current_sensor()
    if sensor:
        return sensor.read_current()
    return 0.0

def get_power(voltage: float = 5.0) -> float:
    """
    计算当前功率
    
    Args:
        voltage: 电压值 (V)
        
    Returns:
        功率值 (W)
    """
    current = read_current()
    return current * voltage

if __name__ == "__main__":
    # 测试代码
    print("电流传感器API测试")
    
    # 初始化传感器
    sensor = initialize_current_sensor()
    
    if sensor.is_sensor_connected():
        print("开始电流监测测试...")
        
        # 连续读取10次
        for i in range(10):
            current = sensor.read_current()
            power = get_power()
            print(f"测量 {i+1}: 电流 = {current:.3f} A, 功率 = {power:.3f} W")
            time.sleep(0.5)
            
        # 显示统计信息
        stats = sensor.get_measurement_stats()
        print("\n测量统计:")
        print(f"  测量次数: {stats['count']}")
        print(f"  平均电流: {stats['avg_current']:.3f} A")
        print(f"  最小电流: {stats['min_current']:.3f} A")
        print(f"  最大电流: {stats['max_current']:.3f} A")
        print(f"  标准差: {stats['std_dev']:.3f} A")
        
        sensor.disconnect()
    else:
        print("传感器连接失败")
