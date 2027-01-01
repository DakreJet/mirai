import json
import paho.mqtt.client as mqtt
from datetime import datetime


class MQTTPublisher:
    """
    Publishes per-frame person data to an MQTT broker over a direct ethernet link.

    Topic: robot/persons
    Payload: JSON with frame number, timestamp, and list of detected persons.
    """

    def __init__(self, broker_ip, port=1883, topic="robot/persons"):
        self.topic  = topic
        self.client = mqtt.Client()

        self.client.on_connect    = self._on_connect
        self.client.on_disconnect = self._on_disconnect

        try:
            self.client.connect(broker_ip, port, keepalive=60)
            self.client.loop_start()  # background thread — never blocks the frame loop
            print(f"[MQTT] Connecting to broker at {broker_ip}:{port} ...")
        except Exception as e:
            print(f"[MQTT] Failed to connect to broker: {e}")

    def _on_connect(self, client, userdata, flags, rc):
        if rc == 0:
            print(f"[MQTT] Connected  (topic: {self.topic})")
        else:
            print(f"[MQTT] Connection failed with code {rc}")

    def _on_disconnect(self, client, userdata, rc):
        if rc != 0:
            print(f"[MQTT] Unexpected disconnection (rc={rc}), will auto-reconnect")

    def publish(self, frame_count, persons):
        """
        Publishes the persons list that main.py already assembled.

        Args:
            frame_count : current frame number (int)
            persons     : list of dicts already built in the terminal print block
        """
        payload = {
            "frame":     frame_count,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "persons":   persons
        }
        self.client.publish(self.topic, json.dumps(payload))

    def disconnect(self):
        self.client.loop_stop()
        self.client.disconnect()
        print("[MQTT] Disconnected from broker")