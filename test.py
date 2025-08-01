import cv2
import numpy as np
import time
import math
from itertools import combinations
from ultralytics import YOLO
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
def get_angle(p1, p2, p3):
    """计算由p1-p2-p3三点在p2点构成的角度"""
    v1 = np.array(p1) - np.array(p2)
    v2 = np.array(p3) - np.array(p2)
    # Handle potential zero vectors
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    if norm_v1 == 0 or norm_v2 == 0:
        return 180.0 # Or some other default, cannot form an angle
    cosine_angle = np.dot(v1, v2) / (norm_v1 * norm_v2)
    angle = np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))
    return angle

def get_dist(p1, p2):
    """计算两点之间的欧几里得距离"""
    return np.linalg.norm(np.array(p1) - np.array(p2))

# ==============================================================================
# --- 1. 用户配置参数 ---
# ==============================================================================
# pytesseract.pytesseract.tesseract_cmd = r"C:\Users\yeli.Y3L1zz\Desktop\电赛\ocr\tesseract.exe"
# tessdata_dir_config = r"C:\Users\yeli.Y3L1zz\Desktop\电赛\ocr\tessdata"

CAMERA_MATRIX = np.array([
    [2.83586361e+03, 0.00000000e+00, 2.04444627e+03],
    [0.00000000e+00, 2.81939387e+03, 1.03487161e+03],
    [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]
], dtype=np.float32)

DIST_COEFFS = np.array([
    4.62732362e-02, 6.54926398e-01, 5.51777858e-04,
    7.10733927e-03, -2.33075206e+00
], dtype=np.float32)

A4_PAPER_REAL_WIDTH_CM = 29.7
A4_PAPER_REAL_HEIGHT_CM = 21.0
CAMERA_INDEX = 1  # 修改为可用的摄像头索引
FRAME_WIDTH = 3840
FRAME_HEIGHT = 2160
WARPED_IMAGE_WIDTH = 594
WARPED_IMAGE_HEIGHT = 420
DISTANCE_CORRECTION_FACTOR = 1.0
SIZE_CORRECTION_FACTOR = 1.0
# 模型路径，避免全局实例化
MODEL_PATH = "best.pt"
NUM_MODEL_PATH = "num.pt"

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

def order_points(pts):
    """对4个顶点进行排序：左上, 右上, 右下, 左下"""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmax(diff)]
    rect[3] = pts[np.argmin(diff)]
    return rect

def find_and_warp_target(frame, K, D, gui_mode=False):
    undistorted_frame = cv2.undistort(frame, K, D, None)
    debug_frame = undistorted_frame.copy()

    # --- 针对黑色边框外轮廓的预处理 ---
    gray = cv2.cvtColor(undistorted_frame, cv2.COLOR_BGR2GRAY)

    # 1. 先进行高斯模糊，减少噪声
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 方法2: 改进的固定阈值
    _, binary = cv2.threshold(blurred, 64, 255, cv2.THRESH_BINARY)

    # 选择效果更好的二值化结果
    binary = binary  # 您可以测试哪个效果更好

    # 3. 反转图像
    binary_inv = cv2.bitwise_not(binary)

    # 4. 形态学操作 - 先闭运算连接断开的边缘，再开运算去除噪声
    # 使用更大的kernel来连接断开的边缘
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    binary_inv = cv2.morphologyEx(binary_inv, cv2.MORPH_CLOSE, kernel_close, iterations=2)

    # 使用较小的kernel去除小噪声
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    binary_inv = cv2.morphologyEx(binary_inv, cv2.MORPH_OPEN, kernel_open, iterations=1)

    # 5. 可选：再次闭运算确保边缘连续
    #kernel_final = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    #binary_inv = cv2.morphologyEx(binary_inv, cv2.MORPH_CLOSE, kernel_final, iterations=1)

    # 只在非GUI模式下显示调试窗口
    if not gui_mode:
        cv2.imshow("Debug: Binary for Outer Contour", cv2.resize(binary_inv, (960, 540)))

    # --- 查找轮廓，现在应该能找到黑框的外轮廓 ---
    contours, _ = cv2.findContours(binary_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        print("未找到轮廓")
        return None, None, None

    # 按面积排序
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    print("找到 {} 个轮廓".format(len(contours)))

    for i, c in enumerate(contours):
        area = cv2.contourArea(c)

        # 黑边框的外轮廓应该是很大的轮廓
        if area < 100000:  # 可以根据实际情况调整
            print("轮廓 {}: 面积太小 {:.0f}".format(i, area))
            continue

        # 四边形检测
        perimeter = cv2.arcLength(c, True)
        if perimeter == 0:
            continue

        approx = cv2.approxPolyDP(c, 0.02 * perimeter, True)

        if len(approx) == 4:
            print("✓ 找到四边形黑框外轮廓，面积: {:.0f}".format(area))

            target_contour = approx

            # 计算像素宽度
            rect = cv2.minAreaRect(c)
            (w_pixel, h_pixel) = rect[1]
            pixel_width_for_D_calc = max(w_pixel, h_pixel)

            # 绘制调试信息
            cv2.drawContours(debug_frame, [target_contour], -1, (0, 255, 0), 5)

            # 只在非GUI模式下显示调试窗口
            if not gui_mode:
                cv2.imshow("Debug: Black Frame Outer Detection", cv2.resize(debug_frame, (960, 540)))

            # 透视变换
            sorted_vertices = order_points(target_contour.reshape(4, 2))
            dst_pts = np.array([[0, 0], [WARPED_IMAGE_WIDTH - 1, 0],
                              [WARPED_IMAGE_WIDTH - 1, WARPED_IMAGE_HEIGHT - 1],
                              [0, WARPED_IMAGE_HEIGHT - 1]], dtype="float32")
            M = cv2.getPerspectiveTransform(sorted_vertices, dst_pts)
            warped_image = cv2.warpPerspective(undistorted_frame, M, (WARPED_IMAGE_WIDTH, WARPED_IMAGE_HEIGHT))

            return warped_image, pixel_width_for_D_calc, sorted_vertices

    print("❌ 未找到合适的黑色边框外轮廓")
    return None, None, None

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
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                print(f"✓ 成功打开摄像头索引: {idx}")
                break
            cap.release()

    if cap is None or not cap.isOpened():
        print("❌ 无法找到可用的摄像头")
        exit()

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    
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

            print("\n==================== 开始10次有效测量 ====================")
            valid_measurements = []
            all_measurements = []
            measurement_count = 0
            saved_images = []

            while len(valid_measurements) < 10:
                measurement_count += 1
                print("\n--- 第 {} 次测量 ---".format(measurement_count))
                
                ret, frame = cap.read()
                if not ret:
                    print("!! 无法获取图像，跳过本次测量")
                    continue
                    
                warped, pixel_width, vertices = find_and_warp_target(frame, CAMERA_MATRIX, DIST_COEFFS)

                if warped is not None:
                    raw_distance_D_cm = (A4_PAPER_REAL_WIDTH_CM * CAMERA_MATRIX[0, 0]) / pixel_width
                    final_distance_D_cm = raw_distance_D_cm * DISTANCE_CORRECTION_FACTOR
                    print("--- Distance D: {:.2f} cm ---".format(final_distance_D_cm))
                    
                    result, debug_warped = None, warped

                    if current_mode == 'basic':
                        result, debug_warped = task_basic_shapes(warped)
                        if result: 
                            size_cm = result['size_cm'] * SIZE_CORRECTION_FACTOR
                            print("  > Found {}, Size x: {:.2f} cm".format(result['type'], size_cm))
                    
                    elif current_mode == 'smallest_square':
                        try:
                            result, debug_warped = task_find_smallest_square_YOLO(warped)
                            if result: 
                                size_cm = result['size_cm']
                                print("  > Found Smallest Square, Size x: {:.2f} cm".format(size_cm))
                        except Exception as e:
                            print("!! YOLO model loading failed: {}".format(str(e)))
                            continue

                    elif current_mode == 'ocr':
                        try:
                            result, debug_warped = task_ocr_square_YOLO(warped, target_ocr_number)
                            if result: 
                                size_cm = result['size_cm']
                                print("  > Found Target '{}', Size x: {:.2f} cm".format(result['number'], size_cm))
                        except Exception as e:
                            print("!! YOLO model loading failed: {}".format(str(e)))
                            continue

                    if result:
                        measurement_data = {
                            'distance': final_distance_D_cm,
                            'size': size_cm,
                            'type': result.get('type', 'unknown'),
                            'image': debug_warped.copy()
                        }
                        all_measurements.append(measurement_data)
                        
                        # 判断是否为有效测量
                        is_valid = True
                        if len(all_measurements) >= 2:  # 至少有2个数据才能比较
                            # 计算与其他测量的误差
                            distance_errors = []
                            size_errors = []
                            for prev_measurement in all_measurements[:-1]:  # 除了当前测量的所有之前测量
                                distance_error = abs(measurement_data['distance'] - prev_measurement['distance'])
                                size_error = abs(measurement_data['size'] - prev_measurement['size'])
                                distance_errors.append(distance_error)
                                size_errors.append(size_error)
                            
                            # 检查误差是否超过阈值
                            max_distance_error = max(distance_errors) if distance_errors else 0
                            max_size_error = max(size_errors) if size_errors else 0
                            
                            if max_distance_error > 3.0:  # 距离误差超过3cm
                                print("  ! 距离误差过大 ({:.2f}cm)，本次测量无效".format(max_distance_error))
                                is_valid = False
                            elif max_size_error > 0.7:  # 边长误差超过7mm
                                print("  ! 尺寸误差过大 ({:.2f}cm)，本次测量无效".format(max_size_error))
                                is_valid = False
                        
                        if is_valid:
                            valid_measurements.append(measurement_data)
                            print("  ✓ 有效测量 {}/10".format(len(valid_measurements)))
                            
                            # 保存第3张图片
                            if len(valid_measurements) == 3:
                                cv2.imwrite("measurement_3.jpg", debug_warped)
                                print("  ★ 已保存第3张测量图片为 measurement_3.jpg")
                        else:
                            print("  ✗ 无效测量，继续下一次")
                    else:
                        print("  > !! 在A4纸内部未找到符合当前任务的目标物 !!")
                else:
                    print("!! 测量失败: 未能在视野中稳定地找到A4纸目标。")
                    
                # 短暂延时避免连续测量
                cv2.waitKey(100)
            
            # 计算平均值和标准差
            distances = [m['distance'] for m in valid_measurements]
            sizes = [m['size'] for m in valid_measurements]
            
            avg_distance = sum(distances) / len(distances)
            avg_size = sum(sizes) / len(sizes)
            
            distance_std = (sum([(d - avg_distance)**2 for d in distances]) / len(distances))**0.5
            size_std = (sum([(s - avg_size)**2 for s in sizes]) / len(sizes))**0.5
            
            print("\n==================== 10次有效测量完成 ====================")
            print("距离 D: 平均值 = {:.2f} cm, 标准差 = {:.2f} cm".format(avg_distance, distance_std))
            print("尺寸: 平均值 = {:.2f} cm, 标准差 = {:.2f} cm".format(avg_size, size_std))
            print("第3张测量图片已保存为 measurement_3.jpg")
            
            # 显示第3张图片
            if len(valid_measurements) >= 3:
                cv2.imshow("第3次有效测量结果", valid_measurements[2]['image'])
                print("按任意键关闭第3张图片显示...")
                cv2.waitKey(0)
                cv2.destroyWindow("第3次有效测量结果")

        if key == 27: break
            
        cv2.imshow("Live Feed", display_frame)

    cap.release()
    cv2.destroyAllWindows()