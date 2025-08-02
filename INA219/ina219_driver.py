#!/usr/bin/env python3
"""
高精度INA219电流传感器驱动程序
适用于44mΩ分流电阻，电流范围0.5A-2.2A峰值
采样间隔0.5秒，恒压5V供电
"""

import time
import logging
from typing import Optional, Dict, Any
from ina219 import INA219, DeviceRangeError


class HighPrecisionINA219:
    """
    高精度INA219电流传感器驱动类

    针对特定应用场景优化：
    - 分流电阻: 44mΩ (0.044Ω)
    - 电流范围: 0.5A-2.2A峰值
    - 采样间隔: 0.5秒
    - 供电电压: 5V恒压
    """

    # 硬件参数
    SHUNT_OHMS = 0.044  # 44mΩ分流电阻
    MAX_EXPECTED_AMPS = 3.0  # 最大预期电流，留有余量
    SUPPLY_VOLTAGE = 5.0  # 恒定供电电压5V
    SAMPLING_INTERVAL = 0.5  # 采样间隔0.5秒

    # 电流阈值定义
    IDLE_CURRENT_THRESHOLD = 0.7  # 待机电流阈值
    NORMAL_CURRENT_THRESHOLD = 1.8  # 正常运行电流阈值
    PEAK_CURRENT_THRESHOLD = 3.0  # 峰值电流阈值

    def __init__(self,
                 address: int = 0x40,
                 busnum: Optional[int] = 6,  # 默认使用I2C总线6
                 log_level: int = logging.INFO):
        """
        初始化INA219传感器

        Args:
            address: I2C地址，默认0x40
            busnum: I2C总线号，默认6
            log_level: 日志级别
        """
        self.address = address
        self.busnum = busnum
        self.log_level = log_level

        # 设置日志
        logging.basicConfig(level=log_level)
        self.logger = logging.getLogger(__name__)

        # 初始化传感器
        try:
            # 总是指定busnum，默认为6
            self.ina = INA219(self.SHUNT_OHMS, self.MAX_EXPECTED_AMPS,
                            busnum=busnum, address=address, log_level=log_level)

            # 配置传感器为高精度模式
            self._configure_high_precision()

            self.logger.info(f"INA219传感器初始化成功 - 地址: 0x{address:02X}, I2C总线: {busnum}")
            self.logger.info(f"分流电阻: {self.SHUNT_OHMS}Ω, 最大电流: {self.MAX_EXPECTED_AMPS}A")

        except Exception as e:
            self.logger.error(f"INA219传感器初始化失败: {e}")
            raise

    def _configure_high_precision(self):
        """
        配置传感器为高精度模式
        针对44mΩ分流电阻和2.2A峰值电流优化
        """
        try:
            # 使用16V量程（足够5V供电）
            # 使用手动增益设置以获得最高精度
            # 对于2.2A峰值电流和44mΩ分流电阻：
            # 最大分流电压 = 2.2A × 0.044Ω = 96.8mV
            # 选择GAIN_4_160MV (160mV量程)提供足够余量

            self.ina.configure(
                voltage_range=self.ina.RANGE_16V,  # 16V电压量程
                gain=self.ina.GAIN_4_160MV,        # 160mV分流电压量程
                bus_adc=self.ina.ADC_128SAMP,      # 128次采样平均，最高精度
                shunt_adc=self.ina.ADC_128SAMP     # 128次采样平均，最高精度
            )

            self.logger.info("传感器配置为高精度模式:")
            self.logger.info("- 电压量程: 16V")
            self.logger.info("- 增益: 160mV (GAIN_4_160MV)")
            self.logger.info("- ADC采样: 128次平均 (转换时间: ~68ms)")

        except Exception as e:
            self.logger.error(f"传感器配置失败: {e}")
            raise

    def read_measurements(self) -> Dict[str, Any]:
        """
        读取所有测量值

        Returns:
            包含所有测量数据的字典
        """
        try:
            # 读取基本测量值
            bus_voltage = self.ina.voltage()  # 负载侧电压
            supply_voltage = self.ina.supply_voltage()  # 供电侧电压
            current_ma = self.ina.current()/1.2035  # 电流(mA)
            current_a = current_ma / 1000.0  # 电流(A)
            power_mw = self.ina.power()  # 功率(mW)
            power_w = power_mw / 1000.0  # 功率(W)
            shunt_voltage = self.ina.shunt_voltage()  # 分流电压(mV)

            # 计算效率（假设理想情况下负载电压应该等于供电电压）
            efficiency = (bus_voltage / self.SUPPLY_VOLTAGE) * 100 if self.SUPPLY_VOLTAGE > 0 else 0

            # 判断工作状态
            status = self._determine_status(current_a)

            measurements = {
                'timestamp': time.time(),
                'bus_voltage_v': round(bus_voltage, 4),
                'supply_voltage_v': round(supply_voltage, 4),
                'current_ma': round(current_ma, 2),
                'current_a': round(current_a, 4),
                'power_mw': round(power_mw, 2),
                'power_w': round(power_w, 4),
                'shunt_voltage_mv': round(shunt_voltage, 4),
                'efficiency_percent': round(efficiency, 2),
                'status': status,
                'overflow': self.ina.current_overflow()
            }

            return measurements

        except DeviceRangeError as e:
            self.logger.warning(f"设备量程溢出: {e}")
            return {
                'timestamp': time.time(),
                'error': 'DeviceRangeError',
                'message': str(e),
                'overflow': True
            }
        except Exception as e:
            self.logger.error(f"读取测量值失败: {e}")
            raise

    def _determine_status(self, current_a: float) -> str:
        """
        根据电流值判断设备工作状态

        Args:
            current_a: 电流值(A)

        Returns:
            设备状态字符串
        """
        if current_a <= self.IDLE_CURRENT_THRESHOLD:
            return "IDLE"  # 待机状态
        elif current_a <= self.NORMAL_CURRENT_THRESHOLD:
            return "NORMAL"  # 正常运行
        elif current_a <= self.PEAK_CURRENT_THRESHOLD:
            return "HIGH"  # 高负载
        else:
            return "OVERLOAD"  # 过载

    def continuous_monitoring(self, duration: Optional[float] = None,
                            callback: Optional[callable] = None) -> None:
        """
        连续监控模式

        Args:
            duration: 监控持续时间(秒)，None为无限监控
            callback: 回调函数，接收测量数据
        """
        start_time = time.time()
        sample_count = 0

        self.logger.info(f"开始连续监控 - 采样间隔: {self.SAMPLING_INTERVAL}秒")
        if duration:
            self.logger.info(f"监控持续时间: {duration}秒")

        try:
            while True:
                # 检查是否达到持续时间
                if duration and (time.time() - start_time) >= duration:
                    break

                # 读取测量值
                measurements = self.read_measurements()
                sample_count += 1

                # 添加采样计数
                measurements['sample_count'] = sample_count
                measurements['elapsed_time'] = time.time() - start_time

                # 调用回调函数
                if callback:
                    callback(measurements)
                else:
                    self._default_display(measurements)

                # 等待下次采样
                time.sleep(self.SAMPLING_INTERVAL)

        except KeyboardInterrupt:
            self.logger.info("监控被用户中断")
        except Exception as e:
            self.logger.error(f"监控过程中发生错误: {e}")
            raise
        finally:
            self.logger.info(f"监控结束 - 总采样次数: {sample_count}")

    def _default_display(self, measurements: Dict[str, Any]) -> None:
        """
        默认的测量值显示函数

        Args:
            measurements: 测量数据字典
        """
        if 'error' in measurements:
            print(f"[错误] {measurements['message']}")
            return

        print(f"\n=== 采样 #{measurements.get('sample_count', 0)} ===")
        print(f"时间: {time.strftime('%H:%M:%S', time.localtime(measurements['timestamp']))}")
        print(f"状态: {measurements['status']}")
        print(f"供电电压: {measurements['supply_voltage_v']:.4f} V")
        print(f"负载电压: {measurements['bus_voltage_v']:.4f} V")
        print(f"电流: {measurements['current_a']:.4f} A ({measurements['current_ma']:.2f} mA)")
        print(f"功率: {measurements['power_w']:.4f} W ({measurements['power_mw']:.2f} mW)")
        print(f"分流电压: {measurements['shunt_voltage_mv']:.4f} mV")
        print(f"效率: {measurements['efficiency_percent']:.2f}%")

        if measurements['overflow']:
            print("⚠️  警告: 检测到电流溢出!")

    def get_single_reading(self) -> Dict[str, Any]:
        """
        获取单次读数

        Returns:
            测量数据字典
        """
        return self.read_measurements()

    def calibrate_zero(self, samples: int = 10) -> float:
        """
        零点校准 - 在无负载情况下校准零点偏移

        Args:
            samples: 校准采样次数

        Returns:
            平均零点偏移值(A)
        """
        self.logger.info(f"开始零点校准 - 采样{samples}次")
        print("请确保传感器处于无负载状态...")
        time.sleep(2)

        current_readings = []
        for i in range(samples):
            measurements = self.read_measurements()
            if 'error' not in measurements:
                current_readings.append(measurements['current_a'])
            time.sleep(0.1)  # 快速采样用于校准
            print(f"校准进度: {i+1}/{samples}", end='\r')

        if current_readings:
            zero_offset = sum(current_readings) / len(current_readings)
            self.logger.info(f"零点校准完成 - 偏移值: {zero_offset:.6f} A")
            return zero_offset
        else:
            self.logger.error("零点校准失败 - 无有效读数")
            return 0.0

    def sleep(self) -> None:
        """进入低功耗模式"""
        self.ina.sleep()
        self.logger.info("传感器进入低功耗模式")

    def wake(self) -> None:
        """从低功耗模式唤醒"""
        self.ina.wake()
        self.logger.info("传感器从低功耗模式唤醒")

    def reset(self) -> None:
        """重置传感器到默认配置"""
        self.ina.reset()
        self.logger.info("传感器已重置")
        # 重新配置为高精度模式
        time.sleep(0.1)
        self._configure_high_precision()

    def is_conversion_ready(self) -> bool:
        """检查转换是否完成"""
        return self.ina.is_conversion_ready()

    def get_sensor_info(self) -> Dict[str, Any]:
        """
        获取传感器配置信息

        Returns:
            传感器配置信息字典
        """
        return {
            'shunt_resistance_ohms': self.SHUNT_OHMS,
            'max_expected_amps': self.MAX_EXPECTED_AMPS,
            'supply_voltage': self.SUPPLY_VOLTAGE,
            'sampling_interval': self.SAMPLING_INTERVAL,
            'i2c_address': f"0x{self.address:02X}",
            'idle_threshold_a': self.IDLE_CURRENT_THRESHOLD,
            'normal_threshold_a': self.NORMAL_CURRENT_THRESHOLD,
            'peak_threshold_a': self.PEAK_CURRENT_THRESHOLD,
            'configuration': {
                'voltage_range': '16V',
                'gain': '160mV (GAIN_4_160MV)',
                'adc_resolution': '128 samples average'
            }
        }


def main():
    """
    主函数 - 演示驱动程序的使用
    """
    print("=== 高精度INA219电流传感器驱动程序 ===")
    print("硬件配置: 44mΩ分流电阻, 5V恒压供电, I2C总线6")
    print("电流范围: 0.5A待机, 1-1.5A运行, 2.2A峰值")
    print("采样间隔: 0.5秒\n")

    try:
        # 初始化传感器
        sensor = HighPrecisionINA219(log_level=logging.INFO)

        # 显示传感器信息
        info = sensor.get_sensor_info()
        print("传感器配置信息:")
        for key, value in info.items():
            if isinstance(value, dict):
                print(f"  {key}:")
                for sub_key, sub_value in value.items():
                    print(f"    {sub_key}: {sub_value}")
            else:
                print(f"  {key}: {value}")
        print()

        # 可选：零点校准
        response = input("是否进行零点校准? (y/N): ").strip().lower()
        if response == 'y':
            zero_offset = sensor.calibrate_zero()
            print(f"零点偏移: {zero_offset:.6f} A\n")

        # 单次读数测试
        print("单次读数测试:")
        reading = sensor.get_single_reading()
        sensor._default_display(reading)

        # 连续监控
        print("\n开始连续监控 (按Ctrl+C停止)...")
        sensor.continuous_monitoring()

    except KeyboardInterrupt:
        print("\n程序被用户中断")
    except Exception as e:
        print(f"程序运行错误: {e}")
        logging.error(f"程序运行错误: {e}", exc_info=True)


if __name__ == "__main__":
    main()