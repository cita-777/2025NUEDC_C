#!/usr/bin/env python3
"""
数字识别数据集采集脚本
用于采集0-8的数字图像，保存到分类目录中
"""

import cv2
import numpy as np
import time
import os
import argparse

# 从test.py中导入相机参数
CAMERA_MATRIX = np.array([
    [2.83586361e+03, 0.00000000e+00, 2.04444627e+03],
    [0.00000000e+00, 2.81939387e+03, 1.03487161e+03],
    [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]
], dtype=np.float32)

DIST_COEFFS = np.array([
    4.62732362e-02, 6.54926398e-01, 5.51777858e-04,
    7.10733927e-03, -2.33075206e+00
], dtype=np.float32)

CAMERA_INDEX = 1
FRAME_WIDTH = 3840
FRAME_HEIGHT = 2160

# 截取区域参数 (在显示窗口960x540中测量，需要转换为原始图像坐标)
DISPLAY_CROP_X1 = 500  # 显示窗口中的坐标
DISPLAY_CROP_Y1 = 260
DISPLAY_CROP_X2 = 540
DISPLAY_CROP_Y2 = 300

# 转换为原始图像坐标 (3840x2160)
CROP_X1 = int(DISPLAY_CROP_X1 * (FRAME_WIDTH / 960))   # 500 * 4 = 2000
CROP_Y1 = int(DISPLAY_CROP_Y1 * (FRAME_HEIGHT / 540))  # 260 * 4 = 1040
CROP_X2 = int(DISPLAY_CROP_X2 * (FRAME_WIDTH / 960))   # 540 * 4 = 2160
CROP_Y2 = int(DISPLAY_CROP_Y2 * (FRAME_HEIGHT / 540))  # 300 * 4 = 1200

# 数据集配置
TRAIN_SAMPLES_RAW = 30      # 原始训练样本数
TEST_SAMPLES_RAW = 5        # 原始测试样本数
AUGMENTATION_FACTOR = 10    # 每张原始图片生成的增强样本数
TRAIN_SAMPLES = TRAIN_SAMPLES_RAW * AUGMENTATION_FACTOR  # 总训练样本数: 300
TEST_SAMPLES = TEST_SAMPLES_RAW * AUGMENTATION_FACTOR    # 总测试样本数: 50
DIGITS = list(range(9))  # 0-8

def init_camera():
    """初始化摄像头，使用与test.py相同的配置"""
    # 尝试多个摄像头索引
    camera_indices = [CAMERA_INDEX, 0, 1, 2, 3]
    
    for idx in camera_indices:
        print(f"尝试摄像头索引: {idx}")
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                print(f"✓ 成功打开摄像头索引: {idx}")
                break
            cap.release()
    
    if cap is None or not cap.isOpened():
        raise RuntimeError("❌ 无法找到可用的摄像头")
    
    # 设置摄像头参数
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    
    return cap

def create_directories():
    """创建数据集目录结构"""
    base_dir = "digits"
    
    for split in ['train', 'test']:
        for digit in DIGITS:
            dir_path = os.path.join(base_dir, split, str(digit))
            os.makedirs(dir_path, exist_ok=True)
            print(f"创建目录: {dir_path}")

def preprocess_image(frame):
    """
    图像预处理，与test.py中数字识别保持一致
    在test.py中，数字识别直接使用透视变换后的图像，没有额外预处理
    """
    # 去畸变处理（与test.py保持一致）
    undistorted_frame = cv2.undistort(frame, CAMERA_MATRIX, DIST_COEFFS, None)
    
    # 截取指定区域
    cropped = undistorted_frame[CROP_Y1:CROP_Y2, CROP_X1:CROP_X2]
    
    return cropped

def generate_augmented_samples(image, base_filename, digit, split, count):
    """
    生成数据增强样本
    主要使用旋转和模糊增强，每张原始图片生成10张增强样本
    """
    augmented_files = []
    
    # 保存原始图片
    original_filepath = os.path.join("digits", split, str(digit), f"{base_filename}_original.jpg")
    cv2.imwrite(original_filepath, image)
    augmented_files.append(original_filepath)
    
    # 生成增强样本
    for i in range(AUGMENTATION_FACTOR - 1):  # -1因为已经保存了原始图片
        augmented_image = image.copy()
        
        # 随机选择增强类型组合
        augment_types = []
        
        # 70%概率旋转
        if np.random.random() < 0.7:
            augment_types.append('rotate')
        
        # 60%概率模糊
        if np.random.random() < 0.6:
            augment_types.append('blur')
        
        # 30%概率噪声
        if np.random.random() < 0.3:
            augment_types.append('noise')
        
        # 20%概率亮度调整
        if np.random.random() < 0.2:
            augment_types.append('brightness')
        
        # 如果没有选中任何增强，至少应用旋转
        if not augment_types:
            augment_types = ['rotate']
        
        # 应用增强
        for aug_type in augment_types:
            if aug_type == 'rotate':
                augmented_image = apply_rotation(augmented_image)
            elif aug_type == 'blur':
                augmented_image = apply_blur(augmented_image)
            elif aug_type == 'noise':
                augmented_image = apply_noise(augmented_image)
            elif aug_type == 'brightness':
                augmented_image = apply_brightness(augmented_image)
        
        # 保存增强样本
        aug_filename = f"{base_filename}_aug_{i+1:02d}_{'_'.join(augment_types)}.jpg"
        aug_filepath = os.path.join("digits", split, str(digit), aug_filename)
        cv2.imwrite(aug_filepath, augmented_image)
        augmented_files.append(aug_filepath)
    
    return augmented_files

def apply_rotation(image):
    """应用随机旋转 (0-360度)"""
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    
    # 随机旋转角度 0-360度
    angle = np.random.uniform(0, 360)
    
    # 创建旋转矩阵
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    
    # 应用旋转
    rotated = cv2.warpAffine(image, rotation_matrix, (w, h), 
                            flags=cv2.INTER_LINEAR, 
                            borderMode=cv2.BORDER_REFLECT)
    
    return rotated

def apply_blur(image):
    """应用随机模糊"""
    blur_type = np.random.choice(['gaussian', 'motion', 'median'])
    
    if blur_type == 'gaussian':
        # 高斯模糊
        kernel_size = np.random.choice([3, 5, 7, 9])
        sigma = np.random.uniform(0.5, 2.0)
        blurred = cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)
        
    elif blur_type == 'motion':
        # 运动模糊
        kernel_size = np.random.randint(5, 15)
        angle = np.random.uniform(0, 180)
        
        # 创建运动模糊核
        kernel = np.zeros((kernel_size, kernel_size))
        kernel[int((kernel_size-1)/2), :] = np.ones(kernel_size)
        kernel = kernel / kernel_size
        
        # 旋转核
        M = cv2.getRotationMatrix2D((kernel_size/2, kernel_size/2), angle, 1)
        kernel = cv2.warpAffine(kernel, M, (kernel_size, kernel_size))
        
        blurred = cv2.filter2D(image, -1, kernel)
        
    else:  # median
        # 中值模糊
        kernel_size = np.random.choice([3, 5, 7])
        blurred = cv2.medianBlur(image, kernel_size)
    
    return blurred

def apply_noise(image):
    """应用随机噪声"""
    noise_type = np.random.choice(['gaussian', 'salt_pepper'])
    
    if noise_type == 'gaussian':
        # 高斯噪声
        noise = np.random.normal(0, np.random.uniform(5, 15), image.shape).astype(np.uint8)
        noisy = cv2.add(image, noise)
    else:
        # 椒盐噪声
        noisy = image.copy()
        prob = np.random.uniform(0.01, 0.05)
        
        # 盐噪声
        salt = np.random.random(image.shape[:2]) < prob/2
        noisy[salt] = 255
        
        # 椒噪声  
        pepper = np.random.random(image.shape[:2]) < prob/2
        noisy[pepper] = 0
    
    return noisy

def apply_brightness(image):
    """应用亮度调整"""
    # 随机亮度因子 0.7-1.3
    brightness_factor = np.random.uniform(0.7, 1.3)
    
    # 转换为浮点数进行计算
    bright = image.astype(np.float32) * brightness_factor
    
    # 限制在0-255范围内
    bright = np.clip(bright, 0, 255).astype(np.uint8)
    
    return bright

def collect_dataset():
    """主要的数据集采集函数"""
    print("=" * 50)
    print("数字识别数据集采集工具 (数据增强版)")
    print("=" * 50)
    print(f"显示窗口截取区域: ({DISPLAY_CROP_X1}, {DISPLAY_CROP_Y1}) 到 ({DISPLAY_CROP_X2}, {DISPLAY_CROP_Y2})")
    print(f"原始图像截取区域: ({CROP_X1}, {CROP_Y1}) 到 ({CROP_X2}, {CROP_Y2})")
    print(f"截取区域大小: {CROP_X2-CROP_X1} x {CROP_Y2-CROP_Y1} 像素")
    print(f"原始样本需求: 训练集 {TRAIN_SAMPLES_RAW} 张, 测试集 {TEST_SAMPLES_RAW} 张")
    print(f"增强后总量: 训练集 {TRAIN_SAMPLES} 张, 测试集 {TEST_SAMPLES} 张")
    print(f"数据增强: 每张原始图片 → {AUGMENTATION_FACTOR} 张样本 (旋转+模糊为主)")
    print("=" * 50)
    
    # 创建目录
    create_directories()
    
    # 初始化摄像头
    cap = init_camera()
    
    # 统计信息 (记录原始样本数量)
    collected_counts = {
        'train': {digit: 0 for digit in DIGITS},
        'test': {digit: 0 for digit in DIGITS}
    }
    
    current_digit = 0
    current_split = 'train'
    
    print(f"\n开始采集数字 {current_digit} 的 {current_split} 数据")
    print("操作说明:")
    print("  [空格键] - 保存当前截取区域")
    print("  [n] - 下一个数字")
    print("  [t] - 切换到测试集")
    print("  [r] - 切换到训练集")
    print("  [ESC] - 退出")
    print("=" * 50)
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("获取帧失败")
                continue
            
            # 预处理图像
            processed_frame = preprocess_image(frame)
            
            # 创建显示图像
            display_frame = cv2.resize(frame, (960, 540))
            
            # 计算在显示图像上的对应位置 (直接使用显示坐标)
            display_x1 = DISPLAY_CROP_X1
            display_y1 = DISPLAY_CROP_Y1
            display_x2 = DISPLAY_CROP_X2
            display_y2 = DISPLAY_CROP_Y2
            
            # 在显示图像上绘制截取区域
            cv2.rectangle(display_frame, (display_x1, display_y1), (display_x2, display_y2), (0, 255, 0), 2)
            
            # 添加信息文本
            raw_target = TRAIN_SAMPLES_RAW if current_split == 'train' else TEST_SAMPLES_RAW
            total_target = TRAIN_SAMPLES if current_split == 'train' else TEST_SAMPLES
            info_text = f"数字: {current_digit} | {current_split.upper()} | 原始: {collected_counts[current_split][current_digit]}/{raw_target}"
            target_text = f"增强后总计: {collected_counts[current_split][current_digit] * AUGMENTATION_FACTOR}/{total_target}"
            
            cv2.putText(display_frame, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(display_frame, target_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(display_frame, "CROP AREA", (display_x1, display_y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            # 显示截取区域的放大版本
            if processed_frame.size > 0:
                enlarged_crop = cv2.resize(processed_frame, (200, 200), interpolation=cv2.INTER_NEAREST)
                cv2.imshow("Cropped Region (Enlarged)", enlarged_crop)
            
            cv2.imshow("Data Collection", display_frame)
            
            # 键盘检测
            key = cv2.waitKey(1) & 0xFF
            
            if key == 27:  # ESC - 退出
                break
            elif key == ord(' '):  # 空格 - 保存样本
                if processed_frame.size > 0:
                    # 生成基础文件名
                    timestamp = int(time.time() * 1000)
                    base_filename = f"{current_split}_{current_digit}_{collected_counts[current_split][current_digit] + 1:03d}_{timestamp}"
                    
                    # 生成增强样本 (包括原始图片)
                    print(f"正在生成数据增强样本...")
                    augmented_files = generate_augmented_samples(processed_frame, base_filename, 
                                                               current_digit, current_split, 
                                                               collected_counts[current_split][current_digit] + 1)
                    
                    collected_counts[current_split][current_digit] += 1
                    
                    print(f"保存完成: {len(augmented_files)} 个文件 (1原始 + {len(augmented_files)-1}增强)")
                    print(f"首个文件: {augmented_files[0]}")
                    
                    raw_target = TRAIN_SAMPLES_RAW if current_split == 'train' else TEST_SAMPLES_RAW
                    print(f"数字 {current_digit} {current_split}: {collected_counts[current_split][current_digit]}/{raw_target} (原始样本)")
                    print(f"增强后总数: {collected_counts[current_split][current_digit] * AUGMENTATION_FACTOR}")
                    
                    # 检查是否完成当前任务
                    if collected_counts[current_split][current_digit] >= raw_target:
                        print(f"✓ 数字 {current_digit} 的 {current_split} 数据采集完成!")
                        print(f"  原始样本: {collected_counts[current_split][current_digit]} 张")
                        print(f"  增强后总计: {collected_counts[current_split][current_digit] * AUGMENTATION_FACTOR} 张")
                        
                        # 自动切换逻辑
                        if current_split == 'train':
                            current_split = 'test'
                            print(f"自动切换到数字 {current_digit} 的测试集")
                        else:
                            current_digit += 1
                            current_split = 'train'
                            if current_digit < len(DIGITS):
                                print(f"自动切换到数字 {current_digit} 的训练集")
                            else:
                                print("🎉 所有数字的数据采集完成!")
                                break
                else:
                    print("截取区域为空，请调整位置")
                    
            elif key == ord('n'):  # n - 下一个数字
                if current_digit < len(DIGITS) - 1:
                    current_digit += 1
                    current_split = 'train'
                    print(f"切换到数字 {current_digit} 的训练集")
                else:
                    print("已经是最后一个数字")
                    
            elif key == ord('t'):  # t - 切换到测试集
                current_split = 'test'
                print(f"切换到数字 {current_digit} 的测试集")
                
            elif key == ord('r'):  # r - 切换到训练集
                current_split = 'train'
                print(f"切换到数字 {current_digit} 的训练集")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        
        # 打印采集统计
        print("\n" + "=" * 50)
        print("采集统计:")
        total_raw_train = sum(collected_counts['train'].values())
        total_raw_test = sum(collected_counts['test'].values())
        total_aug_train = total_raw_train * AUGMENTATION_FACTOR
        total_aug_test = total_raw_test * AUGMENTATION_FACTOR
        
        print(f"原始样本: 训练集 {total_raw_train}, 测试集 {total_raw_test}")
        print(f"增强后总计: 训练集 {total_aug_train}, 测试集 {total_aug_test}")
        print("-" * 30)
        
        for digit in DIGITS:
            train_raw = collected_counts['train'][digit]
            test_raw = collected_counts['test'][digit]
            train_total = train_raw * AUGMENTATION_FACTOR
            test_total = test_raw * AUGMENTATION_FACTOR
            print(f"数字 {digit}: 训练 {train_raw}→{train_total}, 测试 {test_raw}→{test_total}")
        print("=" * 50)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='数字识别数据集采集工具')
    parser.add_argument('--display-crop-x1', type=int, default=DISPLAY_CROP_X1, help='截取区域左上角X坐标(显示窗口坐标)')
    parser.add_argument('--display-crop-y1', type=int, default=DISPLAY_CROP_Y1, help='截取区域左上角Y坐标(显示窗口坐标)') 
    parser.add_argument('--display-crop-x2', type=int, default=DISPLAY_CROP_X2, help='截取区域右下角X坐标(显示窗口坐标)')
    parser.add_argument('--display-crop-y2', type=int, default=DISPLAY_CROP_Y2, help='截取区域右下角Y坐标(显示窗口坐标)')
    parser.add_argument('--train-samples-raw', type=int, default=TRAIN_SAMPLES_RAW, help='每个数字的原始训练样本数')
    parser.add_argument('--test-samples-raw', type=int, default=TEST_SAMPLES_RAW, help='每个数字的原始测试样本数')
    parser.add_argument('--augmentation-factor', type=int, default=AUGMENTATION_FACTOR, help='数据增强倍数')
    
    args = parser.parse_args()
    
    # 更新全局变量
    DISPLAY_CROP_X1, DISPLAY_CROP_Y1 = args.display_crop_x1, args.display_crop_y1
    DISPLAY_CROP_X2, DISPLAY_CROP_Y2 = args.display_crop_x2, args.display_crop_y2
    
    # 重新计算原始图像坐标
    CROP_X1 = int(DISPLAY_CROP_X1 * (FRAME_WIDTH / 960))
    CROP_Y1 = int(DISPLAY_CROP_Y1 * (FRAME_HEIGHT / 540))
    CROP_X2 = int(DISPLAY_CROP_X2 * (FRAME_WIDTH / 960))
    CROP_Y2 = int(DISPLAY_CROP_Y2 * (FRAME_HEIGHT / 540))
    
    TRAIN_SAMPLES_RAW = args.train_samples_raw
    TEST_SAMPLES_RAW = args.test_samples_raw
    AUGMENTATION_FACTOR = args.augmentation_factor
    
    # 重新计算总样本数
    TRAIN_SAMPLES = TRAIN_SAMPLES_RAW * AUGMENTATION_FACTOR
    TEST_SAMPLES = TEST_SAMPLES_RAW * AUGMENTATION_FACTOR
    
    try:
        collect_dataset()
    except KeyboardInterrupt:
        print("\n用户中断采集")
    except Exception as e:
        print(f"采集过程中发生错误: {e}")
