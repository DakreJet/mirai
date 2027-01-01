from ultralytics import YOLO

from src.lanyard_detector import PROMPTS, WORLD_PT

model = YOLO(WORLD_PT)
model.set_classes(PROMPTS)
model.save("lanyard_world.pt")
YOLO("lanyard_world.pt").export(format="ncnn", imgsz=320)
