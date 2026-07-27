import cv2
import time
from ultralytics import YOLO


model = YOLO("yolov8n.pt")


cap = cv2.VideoCapture(0)
prev_time = 0


cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)


window_name = "Real-Time Ball Detection (Optimized)"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

print("Starting Fullscreen Ball Detection... Press 'q' or 'Esc' to exit.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break


    results = model(frame, classes=[32], conf=0.15, imgsz=320, verbose=False)


    for result in results:
        boxes = result.boxes
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            confidence = float(box.conf[0])


            color = (0, 255, 0) if confidence > 0.4 else (0, 255, 255)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            label = f"Ball: {confidence:.2f}"
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


    curr_time = time.time()
    time_diff = curr_time - prev_time
    fps = 1 / time_diff if time_diff > 0 else 0
    prev_time = curr_time

    cv2.putText(frame, f"FPS: {int(fps)}", (30, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)


    cv2.imshow(window_name, frame)


    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:
        break

cap.release()
cv2.destroyAllWindows()