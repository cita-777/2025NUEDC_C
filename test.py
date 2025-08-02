import cv2
import numpy as np
import time
import math
from itertools import combinations
from ultralytics import YOLO

# 导入视觉处理核心模块
from vision_core import (
    find_and_warp_target, order_points, get_angle, get_dist,
    CAMERA_MATRIX, DIST_COEFFS, A4_PAPER_REAL_WIDTH_CM, A4_PAPER_REAL_HEIGHT_CM,
    CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT, WARPED_IMAGE_WIDTH, WARPED_IMAGE_HEIGHT,
    DISTANCE_CORRECTION_FACTOR, SIZE_CORRECTION_FACTOR, MODEL_PATH, NUM_MODEL_PATH
)

# 导入新的标准化测量模块
from measurement_core import (
    StandardizedMeasurement, MeasurementConfig,
    perform_standardized_measurement, get_measurement_summary
)
# ==============================================================================
# --- 0. 辅助几何计算函数 ---
# ==============================================================================
def get_clean_vertices(warped_image):
    """Helper function to get a clean list of all vertices, based on our final debug method."""
    roi = warped_image[int(warped_image.shape[0]*0.01):int(warped_image.shape[0]*0.99),
                       int(warped_image.shape[1]*0.01):int(warped_image.shape[1]*0.99)]
    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred_gray = cv2.GaussianBlur(gray_roi, (5, 5), 0)
    canny_edges = cv2.Canny(blurred_gray, 75, 200)
    contours, hierarchy = cv2.findContours(canny_edges, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

    all_vertices = []
    if hierarchy is not None:
        for i, contour in enumerate(contours):
            if hierarchy[0][i][3] == -1: # Is a parent contour
                if cv2.contourArea(contour) < 500: continue
                perimeter = cv2.arcLength(contour, True)
                epsilon = 0.015 * perimeter # Tuned epsilon
                vertices = cv2.approxPolyDP(contour, epsilon, True)
                for vertex in vertices:
                    all_vertices.append(tuple(vertex[0]))
    return all_vertices, roi

# ==============================================================================
# --- 1. 用户配置参数 ---
# ==============================================================================
# 注意：主要配置参数已移至vision_core.py模块

# ==============================================================================
# --- 2. AI分割重叠正方形 ---
# ==============================================================================
def get_side_length_from_obb(points):
    """Calculates the average side length from 4 OBB points."""
    # points is a 4x2 numpy array of coordinates
    # An OBB's side lengths are the distances between adjacent points
    len1 = get_dist(points[0], points[1])
    len2 = get_dist(points[1], points[2])
    # For a square, these should be almost identical. We average them for robustness.
    return (len1 + len2) / 2.0

def task_find_squares_with_yolo(warped_image, yolo_model):
    """
    The core YOLO inference function. Finds all squares and returns their data.
    """
    # Run inference
    results = yolo_model(warped_image, verbose=False) # verbose=False keeps the console clean
    
    found_squares = []
    # The result object contains the OBB data
    obb_results = results[0].obb
    
    if obb_results.shape[0] > 0: # Check if any objects were detected
        # Iterate through each detected square
        for i in range(len(obb_results.xyxyxyxy)):
            confidence = obb_results.conf[i].item()
            
            # Only consider detections with high confidence
            if confidence > 0.6:
                # Get the 4 corner points of the oriented bounding box
                box_points = obb_results.xyxyxyxy[i].cpu().numpy()
                
                # Calculate the side length in pixels
                side_len_px = get_side_length_from_obb(box_points)
                
                found_squares.append({
                    'box_points': box_points,
                    'side_len_px': side_len_px,
                    'confidence': confidence
                })
                
    return found_squares
# ==============================================================================
# --- 3. 核心功能函数 ---
# ==============================================================================
# 注意：核心视觉处理函数已移至vision_core.py模块

# 注意：_create_safe_region_fallback函数已移至vision_core.py模块

# ==============================================================================
# --- 4. 针对不同赛题的任务分析函数 ---
# ==============================================================================

def task_basic_shapes(warped_image, gui_mode=False):
    """任务1: 基本要求。找到鸟瞰图上唯一的那个目标图形并测量。"""
    # This function remains the same as it handles simple cases.
    cm_per_pixel = A4_PAPER_REAL_WIDTH_CM / warped_image.shape[1]
    roi = warped_image[int(warped_image.shape[0]*0.1):int(warped_image.shape[0]*0.9),
                       int(warped_image.shape[1]*0.1):int(warped_image.shape[1]*0.9)]

    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, binary_roi = cv2.threshold(gray_roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(binary_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return None, warped_image

    main_contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(main_contour) < 500: return None, warped_image

    shape_info = {}
    area = cv2.contourArea(main_contour)
    perimeter = cv2.arcLength(main_contour, True)

    if perimeter == 0: return None, warped_image
    circularity = (4 * np.pi * area) / (perimeter * perimeter)

    if circularity > 0.85:
        shape_info['type'] = 'Circle'
        radius_pixel = np.sqrt(area / np.pi)
        shape_info['size_cm'] = (radius_pixel * 2) * cm_per_pixel
    else:
        epsilon = 0.03 * perimeter
        approx = cv2.approxPolyDP(main_contour, epsilon, True)
        if len(approx) == 3:
            shape_info['type'] = 'Triangle'
            side_pixel = np.sqrt(area * 4 / np.sqrt(3))
            shape_info['size_cm'] = side_pixel * cm_per_pixel
        elif len(approx) == 4:
            shape_info['type'] = 'Square'
            side_pixel = np.sqrt(area)
            shape_info['size_cm'] = side_pixel * cm_per_pixel

    if 'type' in shape_info:
        return shape_info, warped_image

    return None, warped_image

def task_find_smallest_square_YOLO(warped_image, gui_mode=False):
    """
    发挥部分 1 & 2: 使用YOLO找到所有正方形并返回最小的那个。
    """
    # 在函数内部实例化模型，避免线程安全问题
    yolo_model = YOLO(MODEL_PATH)

    cm_per_pixel = A4_PAPER_REAL_WIDTH_CM / warped_image.shape[1]

    # Get all detected squares from the core YOLO function
    all_squares = task_find_squares_with_yolo(warped_image, yolo_model)

    if not all_squares:
        print("  - YOLO model found no squares.")
        return None, warped_image

    print("  - YOLO detected {} square(s)".format(len(all_squares)))

    # Find the square with the minimum side length
    smallest_square = min(all_squares, key=lambda s: s['side_len_px'])

    final_size_cm = smallest_square['side_len_px'] * cm_per_pixel

    print("--- Final Result (YOLO) ---")
    print("  - Found {} square(s).".format(len(all_squares)))
    print("  - Smallest square size: {:.2f} cm".format(final_size_cm))

    # Draw all detected squares for visualization
    for i, square in enumerate(all_squares):
        points = square['box_points'].astype(np.int32)

        # 用不同颜色绘制所有正方形
        cv2.polylines(warped_image, [points], True, (255, 0, 255), 2) # Draw in magenta

        # 标注序号和大小
        center = np.mean(points, axis=0).astype(int)
        size_cm = square['side_len_px'] * cm_per_pixel
        cv2.putText(warped_image, "{}: {:.1f}cm".format(i+1, size_cm), tuple(center - np.array([25, 0])),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)

    # Highlight the smallest one
    points_smallest = smallest_square['box_points'].astype(np.int32)
    cv2.polylines(warped_image, [points_smallest], True, (0, 255, 0), 4) # Draw in green (thicker)

    # 在最小正方形上标注"SMALLEST"
    center_smallest = np.mean(points_smallest, axis=0).astype(int)
    cv2.putText(warped_image, "SMALLEST", tuple(center_smallest - np.array([35, -15])),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    return {'size_cm': final_size_cm, 'type': 'YOLO-Detected Square'}, warped_image


def task_ocr_square_YOLO(warped_image, target_number_str, gui_mode=False):
    """
    使用YOLO定位所有正方形，然后对每个进行数字分类识别。

    Args:
        warped_image (numpy.ndarray): 透视校正后的图像，应为BGR格式
        target_number_str (str): 目标数字字符串 (0-9)
        gui_mode (bool, optional): 是否为GUI模式，GUI模式下不显示调试窗口. Defaults to False.

    Returns:
        tuple: (result_dict, annotated_image)
            - result_dict: 包含识别结果的字典，格式为:
                {'type': str, 'number': str, 'size_cm': float} 或 None (未找到目标)
            - annotated_image: 标注了识别结果的图像

    Raises:
        Exception: 当模型加载失败或图像处理出错时抛出异常

    Note:
        - 函数内部会自动加载 best.pt 和 num.pt 模型
        - 在非GUI模式下会显示调试信息和窗口
        - 置信度阈值设为0.5，低于此值的识别结果标记为"?"
    """
    # 在函数内部实例化模型，避免线程安全问题
    yolo_model = YOLO(MODEL_PATH)
    num_model = YOLO(NUM_MODEL_PATH)

    cm_per_pixel = A4_PAPER_REAL_WIDTH_CM / warped_image.shape[1]

    all_squares = task_find_squares_with_yolo(warped_image, yolo_model)

    if not all_squares:
        print("  - YOLO model found no squares to OCR.")
        return None, warped_image

    print("  - YOLO detected {} square(s)".format(len(all_squares)))

    # 绘制所有检测框
    annotated_image = warped_image.copy()
    for i, square in enumerate(all_squares):
        points = square['box_points'].astype(np.int32)
        cv2.polylines(annotated_image, [points], True, (255, 0, 0), 2)
        center = np.mean(points, axis=0).astype(int)
        cv2.putText(annotated_image, "S{}".format(i+1), tuple(center),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 100, 0), 2)
        print("    Square {}: confidence={:.2f}, size={:.1f}px".format(i+1, square['confidence'], square['side_len_px']))

    # 使用YOLO模型num_model检测数字
    for i, square in enumerate(all_squares):
        box_points = square['box_points']
        # 图像校正
        src_pts = order_points(box_points)
        w_px, h_px = square['side_len_px'], square['side_len_px']
        dst_pts = np.array([[0, 0], [w_px - 1, 0], [w_px - 1, h_px - 1], [0, h_px - 1]], dtype="float32")
        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        unrotated_square_roi = cv2.warpPerspective(warped_image, M, (int(w_px), int(h_px)))

        # 只在非GUI模式下显示校正后的正方形图像用于调试
        if not gui_mode:
            display_roi = cv2.resize(unrotated_square_roi, (200, 200), interpolation=cv2.INTER_NEAREST)
            cv2.imshow("Square {} - Original ROI".format(i+1), display_roi)

        # 用数字检测模型num_model检测数字
        results = num_model(unrotated_square_roi, verbose=False)
        recognized_text = None
        confidence = 0.0
        if results and len(results) > 0:
            result = results[0]
            if hasattr(result, 'probs') and result.probs is not None:
                top1_idx = result.probs.top1
                confidence = result.probs.top1conf.item()
                recognized_text = str(top1_idx)
                print("  - Square {} Classification Result: '{}' (confidence: {:.3f})".format(i+1, recognized_text, confidence))
                if confidence <= 0.5:
                    recognized_text = "?"
            else:
                print("    No classification probabilities found")
        else:
            print("    Classification model returned no results")

        # 只在非GUI模式下等待用户查看当前正方形的数字识别结果
        if not gui_mode:
            print("  - Press any key to continue to next square...")
            cv2.waitKey(0)
            cv2.destroyWindow("Square {} - Original ROI".format(i+1))

        # 绘制识别结果
        points = box_points.astype(np.int32)
        text_pos = tuple(points[0] + np.array([10, -10]))
        cv2.putText(annotated_image, "'{}'".format(recognized_text if recognized_text else '?'), text_pos, 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

        if recognized_text == target_number_str:
            print("  >>> MATCH FOUND! Square {} is the target square.".format(i+1))
            final_size_cm = square['side_len_px'] * cm_per_pixel
            cv2.polylines(annotated_image, [points], True, (0, 255, 0), 4)
            center = np.mean(points, axis=0).astype(int)
            cv2.putText(annotated_image, "TARGET", tuple(center - np.array([30, 10])), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            return {'type': 'YOLO+Classification Square', 'number': recognized_text, 'size_cm': final_size_cm}, annotated_image

    print("  - No square with number '{}' was found.".format(target_number_str))
    return None, annotated_image
# ==============================================================================
# --- 5. 高级数字识别接口 ---
# ==============================================================================

def recognize_digit_in_image(warped_image, target_digit, gui_mode=False, confidence_threshold=0.5):
    """
    高级数字识别接口 - 在图像中识别指定数字的正方形

    这是一个更用户友好的接口，封装了底层的YOLO检测和数字分类逻辑。

    Args:
        warped_image (numpy.ndarray): 透视校正后的图像，BGR格式
        target_digit (int or str): 目标数字 (0-9)
        gui_mode (bool, optional): GUI模式，不显示调试窗口. Defaults to False.
        confidence_threshold (float, optional): 数字识别置信度阈值. Defaults to 0.5.

    Returns:
        dict: 识别结果字典，包含以下字段:
            - success (bool): 是否成功找到目标数字
            - result (dict or None): 识别结果，包含 'type', 'number', 'size_cm'
            - annotated_image (numpy.ndarray): 标注后的图像
            - error_message (str or None): 错误信息（如果有）
            - detected_squares (int): 检测到的正方形总数

    Example:
        >>> result = recognize_digit_in_image(warped_img, 5, gui_mode=True)
        >>> if result['success']:
        >>>     print(f"Found digit {result['result']['number']}, size: {result['result']['size_cm']:.2f}cm")
        >>> else:
        >>>     print(f"Failed: {result['error_message']}")
    """
    try:
        # 确保target_digit是字符串格式
        target_number_str = str(target_digit)

        # 验证输入
        if target_number_str not in '0123456789':
            return {
                'success': False,
                'result': None,
                'annotated_image': warped_image,
                'error_message': f"Invalid target digit: {target_digit}. Must be 0-9.",
                'detected_squares': 0
            }

        # 调用底层识别函数
        result, annotated_image = task_ocr_square_YOLO(warped_image, target_number_str, gui_mode)

        # 统计检测到的正方形数量（通过重新检测获得）
        try:
            yolo_model = YOLO(MODEL_PATH)
            all_squares = task_find_squares_with_yolo(warped_image, yolo_model)
            detected_squares = len(all_squares)
        except:
            detected_squares = 0

        if result is not None:
            return {
                'success': True,
                'result': result,
                'annotated_image': annotated_image,
                'error_message': None,
                'detected_squares': detected_squares
            }
        else:
            return {
                'success': False,
                'result': None,
                'annotated_image': annotated_image,
                'error_message': f"Target digit '{target_digit}' not found in image",
                'detected_squares': detected_squares
            }

    except Exception as e:
        return {
            'success': False,
            'result': None,
            'annotated_image': warped_image,
            'error_message': f"Recognition failed: {str(e)}",
            'detected_squares': 0
        }

def simple_digit_recognition(warped_image, target_digit, gui_mode=False):
    """
    简化的数字识别接口 - 只返回是否找到目标数字和尺寸

    Args:
        warped_image (numpy.ndarray): 透视校正后的图像
        target_digit (int or str): 目标数字 (0-9)
        gui_mode (bool, optional): GUI模式. Defaults to False.

    Returns:
        tuple: (found, size_cm, annotated_image)
            - found (bool): 是否找到目标数字
            - size_cm (float or None): 正方形尺寸（厘米），未找到时为None
            - annotated_image (numpy.ndarray): 标注后的图像
    """
    result = recognize_digit_in_image(warped_image, target_digit, gui_mode)

    if result['success']:
        return True, result['result']['size_cm'], result['annotated_image']
    else:
        return False, None, result['annotated_image']

# ==============================================================================
# --- 7. 主程序入口 ---
# ==============================================================================
if __name__ == "__main__":
    # 尝试多个摄像头索引
    cap = None
    camera_indices = [CAMERA_INDEX, 0, 1, 2, 3]

    for idx in camera_indices:
        print(f"尝试摄像头索引: {idx}")
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        if cap.isOpened():
            # USU Camera专用配置
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M','J','P','G'))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
            cap.set(cv2.CAP_PROP_FPS, 30)
            
            # USU摄像头预热
            for _ in range(5):
                cap.grab()
                
            ret, _ = cap.read()
            if ret:
                print(f"✓ 成功打开摄像头索引: {idx}")
                break
            cap.release()

    if cap is None or not cap.isOpened():
        print("❌ 无法找到可用的摄像头")
        exit()
    
    current_mode = None
    target_ocr_number = None

    def print_menu():
        print("\n=============== 请选择任务模式 ===============")
        print("  [1] 基本测量 (测量所有基础图形)")
        print("  [2] 发挥1/2 (找到并测量最小的正方形 - 支持重叠/不完整)")
        print("  [3] 发挥3 (通过编号OCR识别并测量)")
        print("  [4] 发揮4 (测量旋转30-60度的目标物)")
        print("  [s] 开始一次测量")
        print("  [ESC] 退出程序")
        print("============================================")

    print_menu()

    while True:
        ret, frame = cap.read()
        if not ret: break
        
        display_frame = cv2.resize(frame, (960, 540))
        mode_text = "Mode: {}".format(current_mode if current_mode else 'None')
        cv2.putText(display_frame, mode_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('1'): current_mode = 'basic'; print(">> 已切换到 [基本测量] 模式. 按 's' 开始.")
        elif key == ord('2'): current_mode = 'smallest_square'; print(">> 已切换到 [找最小正方形] 模式. 按 's' 开始.")
        elif key == ord('3'): current_mode = 'ocr'; target_ocr_number = input(">> [OCR模式] 请输入要查找的数字编号 (0-9): "); print("目标编号已设为 '{}'. 按 's' 开始.".format(target_ocr_number))
        elif key == ord('4'):
            print(">> [旋转测量模式] 说明: 本系统的透视校正算法已包含旋转处理功能。")
            print("   请直接选择模式 [1], [2], 或 [3] 来测量旋转的目标物即可。")

        if key == ord('s'):
            if current_mode is None:
                print("!! 请先按 1, 2, 或 3 选择一个任务模式 !!")
                continue

            # 使用新的标准化测量逻辑
            config = MeasurementConfig(
                min_valid_measurements=5,
                max_valid_measurements=10,
                timeout_seconds=4.0,
                distance_error_threshold=3.0,
                size_error_threshold=0.7,
                measurement_interval=0.5
            )

            def progress_callback(valid_count, total_attempts, current_result):
                """进度回调函数 - 保存第3张图片"""
                if valid_count == 3 and current_result.success:
                    # 需要获取当前的warped图像来保存
                    # 这里我们使用一个简单的方法来获取图像
                    pass  # 图片保存逻辑将在后面处理

            # 执行标准化测量
            result = perform_standardized_measurement(
                cap, current_mode, target_ocr_number, config, progress_callback
            )

            # 处理测量结果
            if result.success:
                print(f"\n{get_measurement_summary(result)}")

                # 保存第3张图片（如果有足够的测量）
                if len(result.measurements) >= 3:
                    # 重新获取一帧来保存图片
                    ret, frame = cap.read()
                    if ret:
                        warped, _, _ = find_and_warp_target(frame, CAMERA_MATRIX, DIST_COEFFS, gui_mode=False, enable_fallback=True)
                        if warped is not None:
                            cv2.imwrite("measurement_3.jpg", warped)
                            print("  ★ 已保存第3张测量图片为 measurement_3.jpg")

                            # 显示第3张图片
                            cv2.imshow("第3次有效测量结果", warped)
                            print("按任意键关闭第3张图片显示...")
                            cv2.waitKey(0)
                            cv2.destroyWindow("第3次有效测量结果")
            else:
                print(f"\n{get_measurement_summary(result)}")



        if key == 27: break
            
        cv2.imshow("Live Feed", display_frame)

    cap.release()
    cv2.destroyAllWindows()