import os

from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPTS = ["lanyard", "id card", "name badge"]
CUSTOM_MODEL = os.path.join(BASE_DIR, "lanyard_ncnn_model")
CUSTOM_PT = os.path.join(BASE_DIR, "lanyard.pt")
WORLD_NCNN = os.path.join(BASE_DIR, "lanyard_world_ncnn_model")
WORLD_PT = "yolov8s-worldv2.pt"
STRAP_CLASS = "lanyard"


class LanyardDetector:
    def __init__(self, conf_floor=0.2, imgsz=320):
        self.conf_floor = conf_floor
        self.imgsz = imgsz
        if os.path.isdir(CUSTOM_MODEL):
            self.model = YOLO(CUSTOM_MODEL, task="detect")
            self.source = "custom"
        elif os.path.isfile(CUSTOM_PT):
            self.model = YOLO(CUSTOM_PT, task="detect")
            self.source = "custom_pt"
        elif os.path.isdir(WORLD_NCNN):
            self.model = YOLO(WORLD_NCNN, task="detect")
            self.source = "world_ncnn"
        else:
            self.model = YOLO(WORLD_PT)
            self.model.set_classes(PROMPTS)
            self.source = "world_pt"
        print(f"[Lanyard] model: {self.source}")

    def detect(self, crop):
        if crop is None or crop.size == 0 or min(crop.shape[:2]) < 24:
            return 0.0, None
        results = self.model(crop, imgsz=self.imgsz, conf=self.conf_floor, verbose=False)
        return self.score(results)

    def score(self, results):
        best_conf, best_box = 0.0, None
        for r in results:
            for box in r.boxes:
                if self.source.startswith("custom") and r.names[int(box.cls[0])].lower() == STRAP_CLASS:
                    continue
                conf = float(box.conf[0])
                if conf > best_conf:
                    best_conf = conf
                    best_box = [int(v) for v in box.xyxy[0]]
        return best_conf, best_box
