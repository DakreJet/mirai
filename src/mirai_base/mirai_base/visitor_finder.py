#!/usr/bin/env python3
import json
import math
import socket
import threading
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def apply(tf, x, y):
    t = tf.transform.translation
    yaw = yaw_of(tf.transform.rotation)
    c, s = math.cos(yaw), math.sin(yaw)
    return t.x + c * x - s * y, t.y + s * x + c * y


def lidar_range(scan, bearing, expected, window):
    best = None
    for i, r in enumerate(scan.ranges):
        if not math.isfinite(r) or r < scan.range_min or r > scan.range_max:
            continue
        a = scan.angle_min + i * scan.angle_increment
        if abs(math.atan2(math.sin(a - bearing), math.cos(a - bearing))) > window:
            continue
        if best is None or abs(r - expected) < abs(best[0] - expected):
            best = (r, a)
    return best


def combine(person, distance_ok):
    if person.get('face_staff') or person.get('lanyard'):
        return 'staff'
    if not person.get('checked'):
        return 'pending'
    if not distance_ok:
        return 'no_match'
    return 'visitor'


class VisitorFinder(Node):
    def __init__(self):
        super().__init__('visitor_finder')
        self.declare_parameter('host', '0.0.0.0')
        self.declare_parameter('port', 5005)
        self.declare_parameter('scan_topic', 'scan')
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('cam_x', 0.052)
        self.declare_parameter('cam_y', 0.0)
        self.declare_parameter('cam_yaw_deg', 0.0)
        self.declare_parameter('window_deg', 6.0)
        self.declare_parameter('match_abs', 0.5)
        self.declare_parameter('match_rel', 0.25)
        self.declare_parameter('max_range', 6.0)
        g = self.get_parameter
        self.host = str(g('host').value)
        self.port = int(g('port').value)
        self.base_frame = str(g('base_frame').value)
        self.map_frame = str(g('map_frame').value)
        self.cam_x = float(g('cam_x').value)
        self.cam_y = float(g('cam_y').value)
        self.cam_yaw = math.radians(float(g('cam_yaw_deg').value))
        self.window = math.radians(float(g('window_deg').value))
        self.match_abs = float(g('match_abs').value)
        self.match_rel = float(g('match_rel').value)
        self.max_range = float(g('max_range').value)
        self.scan = None
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.create_subscription(LaserScan, str(g('scan_topic').value), self.on_scan, qos_profile_sensor_data)
        self.pub = self.create_publisher(String, 'visitor/target', 10)
        self.last_log = {}

    def on_scan(self, msg):
        self.scan = msg

    def say(self, key, text, every=3.0):
        now = time.monotonic()
        if now - self.last_log.get(key, 0.0) >= every:
            self.last_log[key] = now
            self.get_logger().info(text)

    def on_cv(self, payload):
        persons = payload.get('persons') or []
        if not persons:
            return
        person = persons[0]
        cam_x, cam_z = person.get('cam_x'), person.get('cam_z')
        if cam_x is None or cam_z is None or not (0.2 < cam_z < self.max_range):
            return
        scan = self.scan
        if scan is None:
            self.say('scan', 'no lidar scans')
            return
        fwd, left = cam_z, -cam_x
        c, s = math.cos(self.cam_yaw), math.sin(self.cam_yaw)
        bx = self.cam_x + c * fwd - s * left
        by = self.cam_y + s * fwd + c * left
        try:
            base_in_laser = self.tf.lookup_transform(scan.header.frame_id, self.base_frame, Time())
            laser_in_map = self.tf.lookup_transform(self.map_frame, scan.header.frame_id, Time())
            base_in_map = self.tf.lookup_transform(self.map_frame, self.base_frame, Time())
        except TransformException:
            self.say('tf', 'no map pose yet')
            return
        lx, ly = apply(base_in_laser, bx, by)
        cam_range = math.hypot(lx, ly)
        hit = lidar_range(scan, math.atan2(ly, lx), cam_range, self.window)
        lidar = hit[0] if hit else None
        distance_ok = lidar is not None and abs(lidar - cam_range) <= max(self.match_abs, self.match_rel * cam_range)
        result = combine(person, distance_ok)
        track = person.get('id')
        if result == 'staff':
            self.say(f'staff{track}', f"staff, skip. face {person.get('face_conf')} lanyard {person.get('lanyard_conf')}")
            return
        if result == 'pending':
            return
        lidar_txt = f'{lidar:.2f}' if lidar is not None else 'none'
        if result == 'no_match':
            self.say(f'nomatch{track}', f'lidar disagrees. cam {cam_range:.2f} lidar {lidar_txt}')
            return
        px, py = apply(laser_in_map, lidar * math.cos(hit[1]), lidar * math.sin(hit[1]))
        rx, ry = base_in_map.transform.translation.x, base_in_map.transform.translation.y
        self.say(f'visitor{track}', f'visitor spotted. cam {cam_range:.2f} lidar {lidar_txt} at {px:.2f} {py:.2f}')
        msg = String()
        msg.data = json.dumps({
            'track': track, 'x': round(px, 3), 'y': round(py, 3), 'rx': round(rx, 3), 'ry': round(ry, 3),
            'cam': round(cam_range, 3), 'lidar': round(lidar, 3),
            'face': person.get('face_conf'), 'lanyard': person.get('lanyard_conf'),
        })
        self.pub.publish(msg)

    def serve(self):
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((self.host, self.port))
        server.listen(1)
        self.get_logger().info(f'waiting for miraiCV on {self.port}')
        while rclpy.ok():
            conn, addr = server.accept()
            self.get_logger().info(f'miraiCV in from {addr[0]}')
            with conn, conn.makefile('r', encoding='utf-8', errors='replace') as lines:
                try:
                    for line in lines:
                        try:
                            payload = json.loads(line)
                        except ValueError:
                            continue
                        if isinstance(payload, dict):
                            self.on_cv(payload)
                except OSError:
                    pass
            self.get_logger().warn('miraiCV gone')


def main():
    rclpy.init()
    node = VisitorFinder()
    threading.Thread(target=node.serve, daemon=True).start()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
