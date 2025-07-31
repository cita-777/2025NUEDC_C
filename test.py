import cv2
import numpy as np
import time
import pytesseract 
import math
from itertools import combinations
# 尝试导入YOLO，如果失败则设为None
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    print("警告: ultralytics包未安装，YOLO功能将不可用")
    YOLO = None
    YOLO_AVAILABLE = False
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
CAMERA_INDEX = 0
FRAME_WIDTH = 3840
FRAME_HEIGHT = 2160
WARPED_IMAGE_WIDTH = 594
WARPED_IMAGE_HEIGHT = 420
DISTANCE_CORRECTION_FACTOR = 1.0
SIZE_CORRECTION_FACTOR = 1.0

# 调试模式控制 - GUI模式下应该关闭调试窗口
DEBUG_MODE = False

# 尝试加载YOLO模型，如果失败则设为None
if YOLO_AVAILABLE:
    try:
        model = YOLO("best.pt")
        print("YOLO模型加载成功")
    except Exception as e:
        print(f"YOLO模型加载失败: {e}")
        model = None
else:
    model = None
    print("YOLO不可用，模型设为None")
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

def find_and_warp_target(frame, K, D):
    undistorted_frame = cv2.undistort(frame, K, D, None)
    debug_frame = undistorted_frame.copy()

    # --- 针对黑色边框外轮廓的预处理 ---
    gray = cv2.cvtColor(undistorted_frame, cv2.COLOR_BGR2GRAY)
    
    # 1. 先进行高斯模糊，减少噪声
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # 方法2: 改进的固定阈值
    _, binary = cv2.threshold(blurred, 70, 255, cv2.THRESH_BINARY)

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
    
    
    if DEBUG_MODE:
        cv2.imshow("Debug: Binary for Outer Contour", cv2.resize(binary_inv, (960, 540)))

    # --- 查找轮廓，现在应该能找到黑框的外轮廓 ---
    contours, _ = cv2.findContours(binary_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: 
        print("未找到轮廓")
        return None, None, None
    
    # 按面积排序
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    
    print(f"找到 {len(contours)} 个轮廓")

    for i, c in enumerate(contours):
        area = cv2.contourArea(c)
        
        # 黑边框的外轮廓应该是很大的轮廓
        if area < 100000:  # 可以根据实际情况调整
            print(f"轮廓 {i}: 面积太小 {area:.0f}")
            continue

        # 四边形检测
        perimeter = cv2.arcLength(c, True)
        if perimeter == 0: 
            continue
            
        approx = cv2.approxPolyDP(c, 0.02 * perimeter, True)
        
        if len(approx) == 4:
            print(f"✓ 找到四边形黑框外轮廓，面积: {area:.0f}")
            
            target_contour = approx
            
            # 计算像素宽度
            rect = cv2.minAreaRect(c)
            (w_pixel, h_pixel) = rect[1]
            pixel_width_for_D_calc = max(w_pixel, h_pixel)
            
            # 绘制调试信息
            cv2.drawContours(debug_frame, [target_contour], -1, (0, 255, 0), 5)
            
            if DEBUG_MODE:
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

def task_basic_shapes(warped_image):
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

def task_find_smallest_square_YOLO(warped_image, yolo_model):
    """
    发挥部分 1 & 2: 使用YOLO找到所有正方形并返回最小的那个。
    """
    cm_per_pixel = A4_PAPER_REAL_WIDTH_CM / warped_image.shape[1]
    
    # Get all detected squares from the core YOLO function
    all_squares = task_find_squares_with_yolo(warped_image, yolo_model)
    
    if not all_squares:
        print("  - YOLO model found no squares.")
        return None, warped_image
        
    print(f"  - YOLO detected {len(all_squares)} square(s)")
        
    # Find the square with the minimum side length
    smallest_square = min(all_squares, key=lambda s: s['side_len_px'])
    
    final_size_cm = smallest_square['side_len_px'] * cm_per_pixel
    
    print(f"--- Final Result (YOLO) ---")
    print(f"  - Found {len(all_squares)} square(s).")
    print(f"  - Smallest square size: {final_size_cm:.2f} cm")

    # Draw all detected squares for visualization
    for i, square in enumerate(all_squares):
        points = square['box_points'].astype(np.int32)
        
        # 用不同颜色绘制所有正方形
        cv2.polylines(warped_image, [points], True, (255, 0, 255), 2) # Draw in magenta
        
        # 标注序号和大小
        center = np.mean(points, axis=0).astype(int)
        size_cm = square['side_len_px'] * cm_per_pixel
        cv2.putText(warped_image, f"{i+1}: {size_cm:.1f}cm", tuple(center - np.array([25, 0])), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)
        
    # Highlight the smallest one
    points_smallest = smallest_square['box_points'].astype(np.int32)
    cv2.polylines(warped_image, [points_smallest], True, (0, 255, 0), 4) # Draw in green (thicker)
    
    # 在最小正方形上标注"SMALLEST"
    center_smallest = np.mean(points_smallest, axis=0).astype(int)
    cv2.putText(warped_image, "SMALLEST", tuple(center_smallest - np.array([35, -15])), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    return {'size_cm': final_size_cm, 'type': 'YOLO-Detected Square'}, warped_image


def task_ocr_square_YOLO(warped_image, yolo_model, target_number_str):
    """
    发挥部分 3: 使用YOLO定位所有正方形，然后对每个进行OCR。
    (版本2：强化了OCR预处理和配置，以提高单数字识别率)
    """
    cm_per_pixel = A4_PAPER_REAL_WIDTH_CM / warped_image.shape[1]
    
    all_squares = task_find_squares_with_yolo(warped_image, yolo_model)
    
    if not all_squares:
        print("  - YOLO model found no squares to OCR.")
        return None, warped_image
        
    print(f"  - YOLO detected {len(all_squares)} square(s)")
        
    gray_warped = cv2.cvtColor(warped_image, cv2.COLOR_BGR2GRAY)

    # 绘制所有检测框
    annotated_image = warped_image.copy()
    for i, square in enumerate(all_squares):
        points = square['box_points'].astype(np.int32)
        cv2.polylines(annotated_image, [points], True, (255, 0, 0), 2)
        center = np.mean(points, axis=0).astype(int)
        cv2.putText(annotated_image, f"S{i+1}", tuple(center), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 100, 0), 2)
        print(f"    Square {i+1}: confidence={square['confidence']:.2f}, size={square['side_len_px']:.1f}px")

    # 核心OCR识别流程
    for i, square in enumerate(all_squares):
        box_points = square['box_points']
        
        # --- 图像校正 --- (这部分逻辑保持不变，它做得很好)
        src_pts = order_points(box_points)
        w_px, h_px = square['side_len_px'], square['side_len_px']
        dst_pts = np.array([[0, 0], [w_px - 1, 0], [w_px - 1, h_px - 1], [0, h_px - 1]], dtype="float32")
        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        unrotated_square_roi = cv2.warpPerspective(gray_warped, M, (int(w_px), int(h_px)))

        # ==================== OCR 预处理强化 Start ====================
        
        # 1. 颜色反转和二值化：这是关键的第一步。
        #    您之前的 THRESH_BINARY_INV + THRESH_OTSU 是正确的，我们继续使用。
        _, ocr_ready = cv2.threshold(unrotated_square_roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # 2. 寻找最大轮廓并裁剪：这是为了去除因透视变换产生的多余黑边，只保留数字本身。
        contours, _ = cv2.findContours(ocr_ready, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            # 找到最大的轮廓，也就是我们的数字
            largest_contour = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(largest_contour)
            
            # 裁剪出只包含数字的最小矩形区域
            digit_only = ocr_ready[y:y+h, x:x+w]
        else:
            # 如果没有找到轮廓，就使用原图，避免崩溃
            digit_only = ocr_ready

        # 3. 调整尺寸并添加边框：这是为了让字符大小符合Tesseract的“最佳实践”。
        #    Tesseract偏爱高度在30-50像素的字符，且周围有留白。
        
        TARGET_CHAR_HEIGHT = 40  # 设定一个理想的字符高度
        
        # 计算缩放比例并调整尺寸
        scale = TARGET_CHAR_HEIGHT / digit_only.shape[0] if digit_only.shape[0] > 0 else 1.0
        resized_w = int(digit_only.shape[1] * scale)
        resized_h = int(digit_only.shape[0] * scale)
        resized_digit = cv2.resize(digit_only, (resized_w, resized_h), interpolation=cv2.INTER_CUBIC)

        # 添加一个10像素的白色边框（因为我们的数字是黑色的）
        padding = 15
        ocr_final_input = cv2.copyMakeBorder(resized_digit, padding, padding, padding, padding, 
                                             cv2.BORDER_CONSTANT, value=[0, 0, 0]) # 黑色背景，所以边框是黑色
        
        # ===================== OCR 预处理强化 End ======================

        # --- Tesseract 配置优化 ---
        # PSM 7:  将图像视为单个文本行。
        # PSM 8:  将图像视为单个单词。
        # PSM 10: 将图像视为单个字符。  <-- 这是最适合我们场景的模式！
        # PSM 13: 原始Tesseract模式，仅使用LSTM。对于单个字符有时效果也很好。
        
        # 我们将尝试两种最有效的配置
        custom_config_10 = r'--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789'
        custom_config_7 = r'--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789'
        
        recognized_text = pytesseract.image_to_string(ocr_final_input, config=custom_config_10, lang='eng').strip()
        
        # 如果PSM 10失败，尝试PSM 7作为备用方案
        if not recognized_text:
            print("  - PSM 10 failed, trying PSM 7 as fallback...")
            recognized_text = pytesseract.image_to_string(ocr_final_input, config=custom_config_7, lang='eng').strip()
        
        print(f"  - Square {i+1} OCR Result: '{recognized_text}'")
        
        # --- 后续逻辑保持不变 ---
        points = box_points.astype(np.int32)
        text_pos = tuple(points[0] + np.array([10, -10]))
        cv2.putText(annotated_image, f"'{recognized_text}'", text_pos, 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        
        if recognized_text == target_number_str:
            print(f"  >>> MATCH FOUND! Square {i+1} is the target square.")
            final_size_cm = square['side_len_px'] * cm_per_pixel
            cv2.polylines(annotated_image, [points], True, (0, 255, 0), 4)
            center = np.mean(points, axis=0).astype(int)
            cv2.putText(annotated_image, "TARGET", tuple(center - np.array([30, 10])), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            return {'type': 'YOLO+OCR Square', 'number': recognized_text, 'size_cm': final_size_cm}, annotated_image
            
    print(f"  - No square with number '{target_number_str}' was found.")
    return None, annotated_image

# ==============================================================================
# --- 5. 主程序入口 ---
# ==============================================================================
if __name__ == "__main__":
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened(): exit()
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    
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
        mode_text = f"Mode: {current_mode if current_mode else 'None'}"
        cv2.putText(display_frame, mode_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('1'): current_mode = 'basic'; print(">> 已切换到 [基本测量] 模式. 按 's' 开始.")
        elif key == ord('2'): current_mode = 'smallest_square'; print(">> 已切换到 [找最小正方形] 模式. 按 's' 开始.")
        elif key == ord('3'): current_mode = 'ocr'; target_ocr_number = input(">> [OCR模式] 请输入要查找的数字编号 (0-9): "); print(f"目标编号已设为 '{target_ocr_number}'. 按 's' 开始.")
        elif key == ord('4'):
            print(">> [旋转测量模式] 说明: 本系统的透视校正算法已包含旋转处理功能。")
            print("   请直接选择模式 [1], [2], 或 [3] 来测量旋转的目标物即可。")

        if key == ord('s'):
            if current_mode is None:
                print("!! 请先按 1, 2, 或 3 选择一个任务模式 !!")
                continue

            print("\n==================== NEW MEASUREMENT ====================")
            warped, pixel_width, vertices = find_and_warp_target(frame, CAMERA_MATRIX, DIST_COEFFS)

            if warped is not None:
                raw_distance_D_cm = (A4_PAPER_REAL_WIDTH_CM * CAMERA_MATRIX[0, 0]) / pixel_width
                final_distance_D_cm = raw_distance_D_cm * DISTANCE_CORRECTION_FACTOR
                print(f"--- Distance D: {final_distance_D_cm:.2f} cm ---")
                
                result, debug_warped = None, warped

                if current_mode == 'basic':
                    result, debug_warped = task_basic_shapes(warped)
                    if result: print(f"  > Found {result['type']}, Size x: {result['size_cm'] * SIZE_CORRECTION_FACTOR:.2f} cm")
                
                elif current_mode == 'smallest_square':
                    if model:
                        print("here")
                        result, debug_warped = task_find_smallest_square_YOLO(warped,model)
                        if result: print(f"  > Found Smallest Square, Size x: {result['size_cm']:.2f} cm")
                    else:
                        print("!! YOLO model not loaded. Cannot perform this task.")
                    #result, debug_warped = task_DEBUG_draw_corners(warped)

                    #result, debug_warped = task_find_by_corners(warped)
                    #if result: print(f"  > Found Smallest {result['type']}, Size x: {result['size_cm'] * SIZE_CORRECTION_FACTOR:.2f} cm")

                elif current_mode == 'ocr':
                    if model:
                        result, debug_warped = task_ocr_square_YOLO(warped, model, target_ocr_number)
                        if result: print(f"  > Found Target '{result['number']}', Size x: {result['size_cm']:.2f} cm")
                    else:
                        print("!! YOLO model not loaded. Cannot perform this task.")
                    #result, debug_warped = task_ocr_square_robust(warped, target_ocr_number)
                    #if result: print(f"  > Found Target '{result['number']}', Size x: {result['size_cm'] * SIZE_CORRECTION_FACTOR:.2f} cm")

                if DEBUG_MODE:
                    cv2.imshow("Warped Image (鸟瞰图)", debug_warped)
                
                if not result:
                     print("  > !! 在A4纸内部未找到符合当前任务的目标物 !!")
            else:
                print("!! 测量失败: 未能在视野中稳定地找到A4纸目标。")

        if key == 27: break
            
        if DEBUG_MODE:
            cv2.imshow("Live Feed", display_frame)

    cap.release()
    cv2.destroyAllWindows()