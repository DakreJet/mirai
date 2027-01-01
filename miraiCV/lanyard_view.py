import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

try:
    from picamera2 import Picamera2
except ImportError:
    Picamera2 = None

from src.face_detector import FaceDetector
from src.lanyard_detector import LanyardDetector
import src.verify as verify

PORT = 8090
CAM = 1
WEBCAM = 0
W, H = (1230, 929) if Picamera2 else (1280, 720)
MIN_CONF = verify.LANYARD_MIN_CONF

latest = {'jpg': None}
lock = threading.Lock()


def draw_boxes(img, results, dx, dy, color):
    best = 0.0
    for r in results:
        names = r.names
        for box in r.boxes:
            conf = float(box.conf[0])
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
            label = f"{names[int(box.cls[0])]} {conf:.2f}"
            cv2.rectangle(img, (x1 + dx, y1 + dy), (x2 + dx, y2 + dy), color, 3)
            cv2.putText(img, label, (x1 + dx, max(20, y1 + dy - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            best = max(best, conf)
    return best


def open_camera():
    global W, H
    if Picamera2:
        cam = Picamera2(CAM)
        cam.configure(cam.create_preview_configuration(main={"format": "BGR888", "size": (W, H)}))
        cam.start()
        return lambda: cv2.cvtColor(cam.capture_array(), cv2.COLOR_RGB2BGR)
    cap = cv2.VideoCapture(WEBCAM)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or W
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or H

    def grab():
        ok, frame = cap.read()
        return frame if ok else None
    return grab


def loop():
    faces = FaceDetector()
    lanyard = LanyardDetector()
    grab = open_camera()
    prev = time.time()
    while True:
        frame = grab()
        if frame is None:
            time.sleep(0.05)
            continue
        out = frame.copy()
        found = faces.detect_all(frame)
        verdicts = []
        for visible, bbox in found:
            if not visible or bbox is None:
                continue
            fx1, fy1, fx2, fy2 = bbox
            cv2.rectangle(out, (fx1, fy1), (fx2, fy2), (0, 200, 0), 2)
            fw, fh = fx2 - fx1, fy2 - fy1
            x1, x2 = max(0, int(fx1 - fw)), min(W, int(fx2 + fw))
            y1, y2 = max(0, int(fy1 + fh * 0.5)), min(H, int(fy2 + fh * 3.5))
            crop = frame[y1:y2, x1:x2]
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 220, 255), 2)
            if crop.size == 0 or min(crop.shape[:2]) < 24:
                continue
            res = lanyard.model(crop, imgsz=lanyard.imgsz, conf=lanyard.conf_floor, verbose=False)
            draw_boxes(out, res, x1, y1, (0, 0, 255))
            best, _ = lanyard.score(res)
            verdicts.append(best)
            tag = f"LANYARD {best:.2f} -> STAFF" if best >= MIN_CONF else f"lanyard {best:.2f} -> visitor"
            cv2.putText(out, tag, (x1, min(H - 10, y2 + 30)), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (0, 0, 255) if best >= MIN_CONF else (255, 255, 255), 3)
        if not found:
            res = lanyard.model(frame, imgsz=lanyard.imgsz, conf=lanyard.conf_floor, verbose=False)
            draw_boxes(out, res, 0, 0, (0, 0, 255))
            cv2.putText(out, "no face: checking the whole picture", (20, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        now = time.time()
        fps = 1.0 / max(now - prev, 1e-3)
        prev = now
        cv2.putText(out, f"{fps:.1f} fps | staff if lanyard >= {MIN_CONF:.2f} | model {lanyard.source}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        ok, jpg = cv2.imencode('.jpg', cv2.resize(out, (W * 2 // 3, H * 2 // 3)), [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            with lock:
                latest['jpg'] = jpg.tobytes()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != '/':
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
        self.end_headers()
        try:
            while True:
                with lock:
                    jpg = latest['jpg']
                if jpg:
                    self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpg + b'\r\n')
                time.sleep(0.1)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *_):
        pass


if __name__ == '__main__':
    threading.Thread(target=loop, daemon=True).start()
    print(f"open http://<miraiCV wifi ip>:{PORT} in a browser, Ctrl+C to stop", flush=True)
    ThreadingHTTPServer(('0.0.0.0', PORT), Handler).serve_forever()
