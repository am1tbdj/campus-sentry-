import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

def detect_persons(frame):
    results = model(frame, classes=[0], conf=0.5)
    detections = []

    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            confidence = float(box.conf[0])
            detections.append({
                "bbox": (x1, y1, x2, y2),
                "confidence": confidence
            })

    return detections


def draw_boxes(frame, detections, alert=False):
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        color = (0, 0, 255) if alert else (0, 255, 0)
        label = "ALERT" if alert else "NORMAL"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return frame


if __name__ == "__main__":
    cap = cv2.VideoCapture(0)
    print("Starting detection... press Q to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detections = detect_persons(frame)
        frame = draw_boxes(frame, detections)

        cv2.imshow("Campus-Sentry Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
