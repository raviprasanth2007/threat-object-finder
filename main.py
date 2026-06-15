import cv2
from ultralytics import YOLO
import numpy as np

# ---------------------------
# Open webcam (external cam try 1)
# ---------------------------
cap = cv2.VideoCapture(0)   # change to 1 if needed

if not cap.isOpened():
    print("❌ Camera not opened")
    exit()

print("✅ Webcam started")

# ---------------------------
# Load YOLO model
# ---------------------------
model = YOLO('yolov8m.pt')
threat_objects = ["knife", "gun", "airplane"]  # airplane → drone

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO detection
    results = model(frame, verbose=False)
    annotated_frame = results[0].plot()

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            label = model.names[cls]
            conf_percent = int(conf * 100)

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            if label.lower() in threat_objects:
                if label.lower() == "airplane":
                    label = "Drone"

                text = f"⚠ {label.capitalize()} {conf_percent}%"
                print(text)

                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2),
                              (0, 0, 255), 3)
                cv2.putText(annotated_frame, text, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                            (0, 0, 255), 2)
            else:
                text = f"{label} {conf_percent}%"
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2),
                              (0, 255, 0), 2)
                cv2.putText(annotated_frame, text, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 255, 0), 2)

    cv2.imshow("Threat Detection (Webcam)", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("✅ Camera stopped")
