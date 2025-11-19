import cv2
from ultralytics import YOLO

class DualYOLORunner:
    def __init__(self, plant_model_path, health_model_path, source=0):
        self.plant_model = YOLO(plant_model_path)
        self.health_model = YOLO(health_model_path)
        self.source = source
        self.use_camera = isinstance(source, int)


def run(self):
    # Initialize video capture
    cap = cv2.VideoCapture(self.source)
    if not cap.isOpened():
        print("Error: Cannot open video source.")
        return

    print(repr("Press 'q' to quit. Press 'c' to toggle camera input (if file source).")) # type: ignore
    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of video stream or cannot fetch frame.")
            break

        # Run both models
        plant_results = self.plant_model(frame)[0]
        health_results = self.health_model(frame)[0]

        # Draw plant detection boxes
        for box in plant_results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            label = f"Plant {cls}: {conf:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Draw health detection boxes
        for box in health_results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            label = f"Health {cls}: {conf:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(frame, label, (x1, y2+20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # Display
        cv2.imshow("Dual YOLOv8 Detection", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c') and not self.use_camera:
            # Toggle camera input if using file
            cap.release()
            self.source = 0  # switch to default camera
            cap = cv2.VideoCapture(self.source)
            self.use_camera = True

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    plant_model_path = "plant_detection_model.pt"
    health_model_path = "plant_health_model.pt"

# Use 0 for camera or "video.mp4" for file
runner = DualYOLORunner(plant_model_path, health_model_path, source=0)
runner.run()
