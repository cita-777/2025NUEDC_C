# INA219高精度电流传感器驱动程序

专为44mΩ分流电阻、5V恒压供电环境设计的高精度INA219电流传感器驱动程序。

## 硬件规格

- **分流电阻**: 44mΩ (0.044Ω)
- **供电电压**: 5V恒压
- **电流范围**: 
  - 待机: 0.5A
  - 正常运行: 1-1.5A
  - 峰值: 2.2A
- **采样间隔**: 0.5秒
- **I2C地址**: 0x40 (默认)
- **I2C总线**: 6

## 特性

- ✅ 高精度测量 (128次采样平均)
- ✅ 自动状态识别 (待机/正常/高负载/过载)
- ✅ 连续监控模式
- ✅ 数据记录功能
- ✅ 零点校准
- ✅ 低功耗模式支持
- ✅ 溢出检测
- ✅ 效率计算

## 安装依赖

```bash
# 安装pi-ina219库
sudo pip3 install pi-ina219

# 启用I2C (如果尚未启用)
sudo raspi-config
# 选择 Interfacing Options -> I2C -> Enable
```

## 快速开始

### 基本使用

```python
from ina219_driver import HighPrecisionINA219

# 初始化传感器
sensor = HighPrecisionINA219()

# 获取单次读数
reading = sensor.get_single_reading()

print(f"电流: {reading['current_a']:.4f} A")
print(f"电压: {reading['bus_voltage_v']:.4f} V")
print(f"功率: {reading['power_w']:.4f} W")
print(f"状态: {reading['status']}")
```

### 连续监控

```python
# 监控30秒
sensor.continuous_monitoring(duration=30)

# 无限监控 (按Ctrl+C停止)
sensor.continuous_monitoring()
```

### 自定义回调函数

```python
def my_callback(measurements):
    if 'error' not in measurements:
        current = measurements['current_a']
        power = measurements['power_w']
        print(f"电流: {current:.4f}A, 功率: {power:.4f}W")

sensor.continuous_monitoring(duration=60, callback=my_callback)
```

## 配置说明

### 传感器配置

驱动程序自动配置为高精度模式：

- **电压量程**: 16V (适合5V供电)
- **增益**: 160mV (GAIN_4_160MV)
- **ADC分辨率**: 128次采样平均
- **转换时间**: ~68ms per reading

### 状态阈值

| 状态 | 电流范围 | 描述 |
|------|----------|------|
| IDLE | ≤ 0.7A | 待机状态 |
| NORMAL | 0.7A - 1.8A | 正常运行 |
| HIGH | 1.8A - 2.2A | 高负载 |
| OVERLOAD | > 2.2A | 过载 |

## API参考

### 类: HighPrecisionINA219

#### 构造函数

```python
HighPrecisionINA219(address=0x40, busnum=6, log_level=logging.INFO)
```

**参数:**
- `address`: I2C地址 (默认: 0x40)
- `busnum`: I2C总线号 (默认: 6)
- `log_level`: 日志级别

#### 主要方法

##### get_single_reading()
获取单次测量数据

**返回:** 包含所有测量值的字典

```python
{
    'timestamp': 1234567890.123,
    'bus_voltage_v': 4.9876,
    'supply_voltage_v': 5.0000,
    'current_ma': 1234.56,
    'current_a': 1.2346,
    'power_mw': 6172.84,
    'power_w': 6.1728,
    'shunt_voltage_mv': 54.32,
    'efficiency_percent': 99.75,
    'status': 'NORMAL',
    'overflow': False
}
```

##### continuous_monitoring(duration=None, callback=None)
连续监控模式

**参数:**
- `duration`: 监控时长(秒)，None为无限监控
- `callback`: 回调函数，接收测量数据

##### calibrate_zero(samples=10)
零点校准

**参数:**
- `samples`: 校准采样次数

**返回:** 零点偏移值(A)

##### sleep() / wake()
低功耗模式控制

##### reset()
重置传感器

##### get_sensor_info()
获取传感器配置信息

## 测试和示例

### 运行测试

```bash
# 基本功能测试
python3 test_ina219_driver.py

# 使用示例
python3 ina219_example.py
```

### 示例脚本功能

1. **基本使用示例** - 演示基本读取功能
2. **连续监控示例** - 演示实时监控
3. **数据记录示例** - 演示CSV数据记录
4. **阈值监控示例** - 演示警告系统
5. **效率分析示例** - 演示功率效率分析
6. **零点校准示例** - 演示校准过程

## 故障排除

### 常见问题

1. **导入错误**: 确保已安装pi-ina219库
   ```bash
   sudo pip3 install pi-ina219
   ```

2. **I2C总线错误**: 确保I2C已启用
   ```bash
   sudo raspi-config
   # Interfacing Options -> I2C -> Enable
   ```

3. **设备未找到**: 检查I2C连接和地址
   ```bash
   sudo i2cdetect -y 6
   ```

4. **读数异常**: 检查分流电阻值和连接

### 调试模式

启用详细日志：

```python
import logging
sensor = HighPrecisionINA219(log_level=logging.DEBUG)
```

## 性能说明

- **采样率**: 每0.5秒一次 (可调整)
- **精度**: 128次采样平均，高精度模式
- **转换时间**: ~68ms per reading
- **电流分辨率**: ~0.1mA (在2.2A量程下)

## 注意事项

1. 确保分流电阻为44mΩ
2. 供电电压应稳定在5V
3. 峰值电流不应长时间超过2.2A
4. 在无负载状态下进行零点校准
5. 定期检查连接和校准

## 许可证

本驱动程序基于pi-ina219库开发，遵循相应的开源许可证。
