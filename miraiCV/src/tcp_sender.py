import socket
import json
import threading
import time


class DetectionSender:
    def __init__(self, host, port):
        self.host = host
        self.port = port
        self.sock = None
        self.lock = threading.Lock()
        self.feedback = {}
        self.feedback_at = 0.0
        self._connect_thread()

    def _connect_thread(self):
        t = threading.Thread(target=self._connect_loop, daemon=True)
        t.start()

    def _connect_loop(self):
        while True:
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.connect((self.host, self.port))
                with self.lock:
                    self.sock = s
                print(f"[TCP] Connected to {self.host}:{self.port}")
                threading.Thread(target=self._read_loop, args=(s,), daemon=True).start()
                return
            except Exception:
                print("[TCP] Connection failed, retrying in 2s...")
                time.sleep(2)

    def _read_loop(self, s):
        try:
            for line in s.makefile('r', encoding='utf-8', errors='replace'):
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if isinstance(msg, dict) and isinstance(msg.get('lidar'), dict):
                    self.feedback, self.feedback_at = msg['lidar'], time.time()
        except (OSError, ValueError):
            pass

    def lidar_for(self, track_id, max_age=2.0):
        if time.time() - self.feedback_at > max_age:
            return None
        return self.feedback.get(str(track_id))

    def send(self, payload):
        with self.lock:
            if self.sock is None:
                return
            try:
                message = json.dumps(payload) + '\n'
                self.sock.sendall(message.encode('utf-8'))
            except Exception:
                print("[TCP] Send failed, reconnecting...")
                self.sock = None
                self._connect_thread()
