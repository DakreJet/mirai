from ultralytics import YOLO
import time


class HumanDetector:
    # conf_treshold bisa dinaik-turunin agar deteksi orang aja (no object)
    def __init__(self, model_path="yolo26n_ncnn_model/", conf_threshold=0.55):
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold

    def detect(self, frame):
        start_time = time.time()

        results = self.model(frame, classes=[0], imgsz=320)

        detections = []

        for r in results:
            boxes = r.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0]
                confidence = float(box.conf[0])

                if confidence < self.conf_threshold:
                    continue

                detections.append({
                    "bbox": [float(x1), float(y1), float(x2), float(y2)],
                    "confidence": confidence
                })

        fps = 1 / (time.time() - start_time)

        return detections, results[0].plot(), fps
