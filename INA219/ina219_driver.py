#!/usr/bin/env python
import time
import threading
import platform
import random

# 检测操作系统
IS_WINDOWS = platform.system() == "Windows"

if not IS_WINDOWS:
    try:
        from ina219 import INA219
        from ina219 import DeviceRangeError
        INA219_AVAILABLE = True
    except ImportError as e:
        print(f"INA219库导入失败: {e}")
        INA219_AVAILABLE = False
else:
    print("检测到Windows系统，跳过INA219硬件初始化")
    INA219_AVAILABLE = False

# 分流电阻值 - 需要与硬件实际值匹配
# 常见值: 0.050 (50mΩ), 0.1 (100mΩ)
SHUNT_OHMS = 0.050  # 50mΩ - 与C++代码保持一致


class INA219Monitor:
    """INA219监控类，支持低功耗模式和线程读取"""

    def __init__(self, shunt_ohms=SHUNT_OHMS, busnum=6, address=0x40):
        self.is_windows = IS_WINDOWS
        self.ina = None

        if not self.is_windows and INA219_AVAILABLE:
            try:
                self.ina = INA219(shunt_ohms, busnum=busnum, address=address)
                print("INA219硬件初始化成功")
                self._configure_high_precision()
            except Exception as e:
                print(f"INA219硬件初始化失败: {e}")
                self.ina = None
        else:
            print("Windows系统或INA219不可用，使用模拟数据")

        self.voltage = 5.0
        self.current = 450.0  # mA
        self.power = 2250.0   # mW
        self.supply_voltage = 5.0
        self.shunt_voltage = 22.5  # mV
        self.is_running = False
        self.thread = None
        self.lock = threading.Lock()
        self.low_power_mode = False

    def _configure_high_precision(self):
        """配置高精度模式"""
        if not self.ina:
            return

        try:
            self.ina.configure(voltage_range=self.ina.RANGE_16V,    # 16V范围，精度更高
                              gain=self.ina.GAIN_8_320MV,          # 最高增益，最高精度
                              bus_adc=self.ina.ADC_64SAMP,         # 64次采样，平衡精度和速度
                              shunt_adc=self.ina.ADC_64SAMP)       # 64次采样，平衡精度和速度
            print("INA219配置为高精度模式")
        except Exception as e:
            print(f"INA219配置失败: {e}")
            try:
                self.ina.configure()  # 使用默认配置
            except:
                pass

    def _configure_auto_gain(self):
        """配置自动增益模式（用于处理超出范围的情况）"""
        self.ina.configure(voltage_range=self.ina.RANGE_32V,      # 扩大电压范围
                          gain=self.ina.GAIN_AUTO,               # 自动增益
                          bus_adc=self.ina.ADC_64SAMP,           # 保持高精度采样
                          shunt_adc=self.ina.ADC_64SAMP)
        print("切换到自动增益模式")

    def _read_sensors(self):
        """读取传感器数据"""
        if not self.ina:
            # Windows系统或硬件不可用，使用模拟数据
            with self.lock:
                # 模拟一些变化
                base_current = 450.0
                variation = random.uniform(-50, 100)  # ±50mA到+100mA变化
                self.current = max(0, base_current + variation)
                self.voltage = 5.0 + random.uniform(-0.1, 0.1)  # 电压小幅波动
                self.power = self.current * self.voltage
                self.supply_voltage = self.voltage
                self.shunt_voltage = self.current * 0.05  # 假设50mΩ分流电阻
            return True

        try:
            with self.lock:
                self.voltage = self.ina.voltage()
                self.current = self.ina.current()
                self.power = self.ina.power()
                self.supply_voltage = self.ina.supply_voltage()
                self.shunt_voltage = self.ina.shunt_voltage()
            return True
        except Exception as e:
            print(f"读取INA219数据失败: {e}")
            # 切换到自动增益模式重试
            try:
                self._configure_auto_gain()
                with self.lock:
                    self.voltage = self.ina.voltage()
                    self.current = self.ina.current()
                    self.power = self.ina.power()
                    self.supply_voltage = self.ina.supply_voltage()
                    self.shunt_voltage = self.ina.shunt_voltage()
                return True
            except Exception as e2:
                print(f"自动增益模式也失败: {e2}")
                return False

    def _monitor_thread(self):
        """监控线程函数"""
        while self.is_running:
            if self.ina and self.low_power_mode:
                # 低功耗模式：唤醒->读取->睡眠
                try:
                    self.ina.wake()
                    time.sleep(0.1)  # 等待唤醒稳定
                except:
                    pass

            # 等待转换完成（仅在有硬件时）
            if self.ina:
                try:
                    while not self.ina.is_conversion_ready():
                        time.sleep(0.01)
                except:
                    pass

            # 读取数据
            success = self._read_sensors()

            if self.ina and self.low_power_mode:
                # 进入睡眠模式
                try:
                    self.ina.sleep()
                except:
                    pass

            if success:
                mode_str = "模拟" if not self.ina else "硬件"
                print(f"[{time.strftime('%H:%M:%S')}] ({mode_str}) "
                      f"电压: {self.voltage:.3f}V, "
                      f"电流: {self.current:.3f}mA, "
                      f"功率: {self.power:.3f}mW")

            # 等待3秒
            time.sleep(3)

    def start_monitoring(self, low_power=False):
        """开始监控"""
        if self.is_running:
            print("监控已在运行中")
            return

        self.low_power_mode = low_power
        self.is_running = True
        self.thread = threading.Thread(target=self._monitor_thread, daemon=True)
        self.thread.start()

        mode_str = "低功耗模式" if low_power else "正常模式"
        print(f"开始INA219监控 - {mode_str}")

    def stop_monitoring(self):
        """停止监控"""
        if not self.is_running:
            print("监控未运行")
            return

        self.is_running = False
        if self.thread:
            self.thread.join(timeout=5)

        # 如果在低功耗模式，确保设备唤醒
        if self.ina and self.low_power_mode:
            try:
                self.ina.wake()
            except:
                pass

        print("监控已停止")

    def get_voltage(self):
        """获取当前电压值"""
        with self.lock:
            return self.voltage

    def get_current(self):
        """获取当前电流值"""
        with self.lock:
            return self.current

    def get_power(self):
        """获取当前功率值"""
        with self.lock:
            return self.power

    def get_supply_voltage(self):
        """获取当前供电电压值"""
        with self.lock:
            return self.supply_voltage

    def get_shunt_voltage(self):
        """获取当前分流电压值"""
        with self.lock:
            return self.shunt_voltage

    def get_all_values(self):
        """获取所有测量值"""
        with self.lock:
            return {
                'voltage': self.voltage,
                'current': self.current,
                'power': self.power,
                'supply_voltage': self.supply_voltage,
                'shunt_voltage': self.shunt_voltage
            }

    def print_current_values(self):
        """打印当前所有测量值"""
        values = self.get_all_values()
        print("=== 当前INA219测量值 ===")
        print(f"总线电压: {values['voltage']:.6f} V")
        print(f"总线电流: {values['current']:.6f} mA")
        print(f"功率: {values['power']:.6f} mW")
        print(f"供电电压: {values['supply_voltage']:.6f} V")
        print(f"分流电压: {values['shunt_voltage']:.6f} mV")


def read_once():
    """单次读取测试"""
    ina = INA219(SHUNT_OHMS, busnum=6)

    # 高精度配置
    ina.configure(voltage_range=ina.RANGE_16V,
                  gain=ina.GAIN_8_320MV,
                  bus_adc=ina.ADC_128SAMP,
                  shunt_adc=ina.ADC_128SAMP)

    print("=== 单次高精度测量 ===")
    try:
        print("Bus Voltage: %.6f V" % ina.voltage())
        print("Bus Current: %.6f mA" % ina.current())
        print("Power: %.6f mW" % ina.power())
        print("Shunt voltage: %.6f mV" % ina.shunt_voltage())
        print("Supply Voltage: %.6f V" % ina.supply_voltage())
    except DeviceRangeError as e:
        print("设备范围错误:", e)


def low_power_demo():
    """低功耗模式演示"""
    print("\n=== 低功耗模式演示 ===")
    ina = INA219(SHUNT_OHMS, busnum=6)
    ina.configure(ina.RANGE_16V)

    for i in range(3):
        print(f"读取 {i+1}/3:")
        print("Voltage: %.3f V" % ina.voltage())
        ina.sleep()
        print("进入睡眠模式...")
        time.sleep(2)  # 模拟长时间睡眠
        ina.wake()
        print("唤醒设备")


if __name__ == "__main__":
    # 创建监控实例
    monitor = INA219Monitor()

    try:
        # 单次读取测试
        read_once()

        # 低功耗演示
        low_power_demo()

        # 启动线程监控（正常模式）
        print("\n=== 启动线程监控（正常模式）===")
        monitor.start_monitoring(low_power=False)

        # 运行10秒
        time.sleep(10)

        # 切换到低功耗模式
        monitor.stop_monitoring()
        print("\n=== 启动线程监控（低功耗模式）===")
        monitor.start_monitoring(low_power=True)

        # 再运行10秒
        time.sleep(10)

        # 测试接口
        print("\n=== 测试数据接口 ===")
        print(f"当前电压: {monitor.get_voltage():.3f} V")
        print(f"当前电流: {monitor.get_current():.3f} mA")
        print(f"当前功率: {monitor.get_power():.3f} mW")

        monitor.print_current_values()

    except KeyboardInterrupt:
        print("\n用户中断")
    finally:
        monitor.stop_monitoring()
        print("程序结束")