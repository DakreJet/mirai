import socket
import json
import time

HOST = '192.168.0.2'
PORT = 5005

with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    s.connect((HOST, PORT))
    print("Connected to Pi 4.")
    count = 0
    while True:
        payload = {
            "timestamp": time.time(),
            "frame": count,
            "persons": [
                {"id": "person_1", "distance": 1.45},
                {"id": "person_2", "distance": 3.20}
            ]
        }
        message = json.dumps(payload) + '\n'
        s.sendall(message.encode('utf-8'))
        print(f"Sent frame {count}")
        count += 1
        time.sleep(0.1)