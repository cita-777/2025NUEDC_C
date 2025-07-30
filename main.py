import cv2
import numpy as np
import time
import pytesseract 
# ==============================================================================
# --- 1. 配置参数 ---
# ==============================================================================
# (这部分保持不变)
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
CAMERA_INDEX = 1
FRAME_WIDTH = 3840
FRAME_HEIGHT = 2160
WARPED_IMAGE_WIDTH = 594
WARPED_IMAGE_HEIGHT = 420
#误差因子校准
DISTANCE_CORRECTION_FACTOR = 1.015

SIZE_CORRECTION_FACTOR = 1
# ==============================================================================
# --- 2. 核心功能函数  ---
# ==============================================================================

def order_points(pts):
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

    # --- 预处理流程 ---
    gray = cv2.cvtColor(undistorted_frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0) # 可以用小一点的核，保留更多细节
    binary_image = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 81, 10)
    
    # --- 使用“开运算”来断开与背景的连接 ---
    # 定义一个开运算的核
    opening_kernel = np.ones((5, 5), np.uint8) 
    # MORPH_OPENING = 先腐蚀再膨胀。这会消除小的噪点和细的连接线。
    binary_image = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, opening_kernel, iterations=3) # 迭代次数可以调整
    
    # 遮罩操作
    mask = np.zeros(binary_image.shape, dtype="uint8")
    h, w = binary_image.shape
    cv2.rectangle(mask, (int(w*0.1), int(h*0.1)), (int(w*0.9), int(h*0.9)), 255, -1)
    binary_image = cv2.bitwise_and(binary_image, binary_image, mask=mask)
    
    cv2.imshow("Debug: Preprocessed Binary Image", cv2.resize(binary_image, (960, 540)))


    contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return None, None, None
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for c in contours:
        if cv2.contourArea(c) < (frame.shape[0] * frame.shape[1] * 0.01): continue

        rotational_rect = cv2.minAreaRect(c)
        (w_pixel, h_pixel) = rotational_rect[1]
        aspect_ratio = max(w_pixel, h_pixel) / min(w_pixel, h_pixel) if min(w_pixel, h_pixel) > 0 else 0
        
        if not (1.3 < aspect_ratio < 1.6): # 将上限从1.5放宽到1.6
            print(f"  - Skipping contour with aspect ratio: {aspect_ratio:.2f}")
            continue

        perimeter = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * perimeter, True)

        if len(approx) == 4:
            target_contour = approx
            pixel_width_for_D_calc = max(w_pixel, h_pixel)
            
            print(f"--- Step 1: A4 Paper Detection SUCCESS! ---")
            print(f"  - Aspect Ratio Check PASSED: {aspect_ratio:.2f}")
            print(f"  - Selected Pixel Width for D: {pixel_width_for_D_calc:.2f} px")

            cv2.drawContours(debug_frame, [c], -1, (0, 0, 255), 3)
            cv2.drawContours(debug_frame, [target_contour], -1, (0, 255, 0), 5)
            box = cv2.boxPoints(rotational_rect).astype(np.int32)
            cv2.drawContours(debug_frame, [box], 0, (255, 0, 0), 2)
            cv2.imshow("Debug: A4 Paper Detection", cv2.resize(debug_frame, (960, 540)))

            sorted_vertices = order_points(target_contour.reshape(4, 2))
            dst_pts = np.array([[0, 0], [WARPED_IMAGE_WIDTH - 1, 0], [WARPED_IMAGE_WIDTH - 1, WARPED_IMAGE_HEIGHT - 1], [0, WARPED_IMAGE_HEIGHT - 1]], dtype="float32")
            M = cv2.getPerspectiveTransform(sorted_vertices, dst_pts)
            warped_image = cv2.warpPerspective(undistorted_frame, M, (WARPED_IMAGE_WIDTH, WARPED_IMAGE_HEIGHT))
            
            return warped_image, pixel_width_for_D_calc, sorted_vertices
            
    return None, None, None


# ==============================================================================
# --- 2. 针对不同赛题的任务分析函数 ---
# ==============================================================================

def task_basic_shapes(warped_image):
    """
    任务1: 基本要求。找到鸟瞰图上唯一的那个目标图形并测量。
    """
    cm_per_pixel = A4_PAPER_REAL_WIDTH_CM / warped_image.shape[1]
    roi = warped_image[int(warped_image.shape[0]*0.1) : int(warped_image.shape[0]*0.9), 
                       int(warped_image.shape[1]*0.1) : int(warped_image.shape[1]*0.9)]

    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, binary_roi = cv2.threshold(gray_roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    contours, _ = cv2.findContours(binary_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return None, warped_image

    # --- 关键修改：既然只有一个目标，就找面积最大的那个轮廓 ---
    main_contour = max(contours, key=cv2.contourArea)
    
    # 面积太小就认为是噪声，直接返回
    if cv2.contourArea(main_contour) < 500:
        return None, warped_image

    cv2.drawContours(warped_image, [main_contour], -1, (0, 255, 255), 2, offset=(int(warped_image.shape[1]*0.1), int(warped_image.shape[0]*0.1)))

    shape_info = {}
    area = cv2.contourArea(main_contour)
    perimeter = cv2.arcLength(main_contour, True)

    # --- 使用我们之前调试好的、最鲁棒的几何判断方法 ---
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
        return shape_info, warped_image # 返回单个结果
    
    return None, warped_image

def task_find_smallest_square(warped_image):
    """
    任务2: 发挥部分1, 2。找到所有正方形，并返回尺寸最小的那个。
    """
    squares = []
    cm_per_pixel = A4_PAPER_REAL_WIDTH_CM / WARPED_IMAGE_WIDTH
    gray = cv2.cvtColor(warped_image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for c in contours:
        if cv2.contourArea(c) < 500: continue
        perimeter = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.04 * perimeter, True)
        if len(approx) == 4:
            (x, y, w, h) = cv2.boundingRect(approx)
            size_cm = w * cm_per_pixel
            squares.append({'size_cm': size_cm, 'contour': c, 'rect': (x,y,w,h)})
    
    if not squares: return None, warped_image

    smallest_square = min(squares, key=lambda s: s['size_cm'])
    # 在图上高亮最小的那个
    (x,y,w,h) = smallest_square['rect']
    cv2.rectangle(warped_image, (x, y), (x + w, y + h), (0, 255, 0), 3)
    return smallest_square, warped_image

def task_ocr_square(warped_image, target_number_str):
    """
    任务3: 发挥部分3。找到所有正方形，OCR识别数字，并返回匹配上的那个。
    """
    cm_per_pixel = A4_PAPER_REAL_WIDTH_CM / WARPED_IMAGE_WIDTH
    gray_warped = cv2.cvtColor(warped_image, cv2.COLOR_BGR2GRAY)
    _, binary_warped = cv2.threshold(gray_warped, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary_warped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for c in contours:
        if cv2.contourArea(c) < 500: continue
        perimeter = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.04 * perimeter, True)
        if len(approx) == 4:
            x, y, w, h = cv2.boundingRect(c)
            roi = gray_warped[y:y+h, x:x+w]
            _, ocr_ready_roi = cv2.threshold(roi, 128, 255, cv2.THRESH_BINARY_INV)
            custom_config = r'--oem 3 --psm 10 -c tessedit_char_whitelist=0123456789'
            recognized_text = pytesseract.image_to_string(ocr_ready_roi, config=custom_config).strip()
            
            if recognized_text == target_number_str:
                size_cm = w * cm_per_pixel
                cv2.rectangle(warped_image, (x, y), (x + w, y + h), (0, 255, 0), 3)
                return {'type': 'Numbered Square', 'number': recognized_text, 'size_cm': size_cm}, warped_image
    return None, warped_image

# ==============================================================================
# --- 3. 主程序入口 (重构成多任务状态机) ---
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
        print("  [2] 发挥1/2 (找到并测量最小的正方形)")
        print("  [3] 发挥3 (通过编号OCR识别并测量)")
        print("  [4] 发揮4 (测量旋转30-60度的目标物)")
        print("  [ESC] 退出程序")
        print("============================================")

    print_menu()

    while True:
        ret, frame = cap.read()
        if not ret: break
        
        display_frame = cv2.resize(frame, (960, 540))
        
        # 显示当前模式
        mode_text = f"Mode: {current_mode if current_mode else 'None'}"
        cv2.putText(display_frame, mode_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

        key = cv2.waitKey(1) & 0xFF

        # --- 模式选择 ---
        if key == ord('1'): current_mode = 'basic'; print(">> 已切换到 [基本测量] 模式. 按 's' 开始.")
        elif key == ord('2'): current_mode = 'smallest_square'; print(">> 已切换到 [找最小正方形] 模式. 按 's' 开始.")
        elif key == ord('3'): current_mode = 'ocr'; target_ocr_number = input(">> [OCR模式] 请输入要查找的数字编号 (0-9): "); print(f"目标编号已设为 '{target_ocr_number}'. 按 's' 开始.")
        elif key == ord('4'):
            print(">> [旋转测量模式] 说明: 本系统的透视校正算法已包含旋转处理功能。")
            print("   请直接选择模式 [1] 或 [2] 来测量旋转的目标物即可。")

        # --- 执行测量 ---
        if key == ord('s'):
            if current_mode is None:
                print("!! 请先按 1, 2, 或 3 选择一个任务模式 !!")
                continue

            print("\n==================== NEW MEASUREMENT ====================")
            warped, pixel_width, vertices = find_and_warp_target(frame, CAMERA_MATRIX, DIST_COEFFS)

            if warped is not None:
                raw_distance_D_cm = (A4_PAPER_REAL_WIDTH_CM * CAMERA_MATRIX[0, 0]) / pixel_width
                final_distance_D_cm = raw_distance_D_cm * DISTANCE_CORRECTION_FACTOR
                
                print(f"--- Distance D (Raw): {raw_distance_D_cm:.2f} cm, Calibrated: {final_distance_D_cm:.2f} cm ---")
                
                result = None # 初始化 result
                debug_warped = warped # 初始化 debug_warped

                if current_mode == 'basic':
                    result, debug_warped = task_basic_shapes(warped)
                    if result:
                        final_size_x_cm = result['size_cm'] * SIZE_CORRECTION_FACTOR
                        print(f"  > Found {result['type']}, Size x (Raw): {result['size_cm']:.2f} cm, Calibrated: {final_size_x_cm:.2f} cm")
                
                elif current_mode == 'smallest_square':
                    result, debug_warped = task_find_smallest_square(warped)
                    if result:
                        final_size_x_cm = result['size_cm'] * SIZE_CORRECTION_FACTOR
                        print(f"  > Found Smallest Square, Size x (Raw): {result['size_cm']:.2f} cm, Calibrated: {final_size_x_cm:.2f} cm")

                elif current_mode == 'ocr':
                    result, debug_warped = task_ocr_square(warped, target_ocr_number)
                    if result:
                        final_size_x_cm = result['size_cm'] * SIZE_CORRECTION_FACTOR
                        print(f"  > Found Target '{result['number']}', Size x (Raw): {result['size_cm']:.2f} cm, Calibrated: {final_size_x_cm:.2f} cm")

                cv2.imshow("Warped Image (鸟瞰图)", debug_warped)
                
                if not result:
                     print("  > !! 在A4纸内部未找到符合当前任务的目标物 !!")
            else:
                print("!! 测量失败: 未能在视野中稳定地找到A4纸目标。")

        # --- 退出程序 ---
        if key == 27: break
            
        cv2.imshow("Live Feed", display_frame)

    cap.release()
    cv2.destroyAllWindows()