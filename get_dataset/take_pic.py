import cv2
import time
import os

# USU Camera专用配置
def init_usu_cam():
    cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
    
    # 关键参数设置
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M','J','P','G'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 3840)  
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 2160)
    cap.set(cv2.CAP_PROP_FPS, 30)

    
    # USU摄像头预热
    for _ in range(5):
        cap.grab()
    return cap

# 创建保存目录
os.makedirs('calib_imgs', exist_ok=True)
count = 0

try:
    cap = init_usu_cam()
    print("摄像头准备就绪，按 k 键拍摄，ESC 键退出")
    
    while True:
        # 获取帧
        for _ in range(3): cap.grab()
        ret, frame = cap.retrieve()
        if not ret:
            print("获取帧失败，重置摄像头...")
            cap.release()
            cap = init_usu_cam()
            continue
            
        # 显示实时画面
        cv2.imshow('Camera Preview (Press k to capture)', frame)
        
        # 键盘检测
        key = cv2.waitKey(1)
        if key == 27:  # ESC键退出
            break
        elif key == ord('k'):  # k键拍摄
            ts = int(time.time()*1000)
            filename = f'calib_imgs/calib_{ts}.jpg'
            cv2.imwrite(filename, frame)
            count += 1
            print(f"已拍摄 {count}/20 - 文件名: {filename}")
            
            if count >= 20:
                print("已完成20张拍摄")
                break

finally:
    cap.release()
    cv2.destroyAllWindows()
    print(f"采集结束，共拍摄 {count} 张图片")
