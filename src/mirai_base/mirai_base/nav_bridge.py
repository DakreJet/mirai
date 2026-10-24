#!/usr/bin/env python3
import json
import math
import os
import signal
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import rclpy
import yaml
from action_msgs.msg import GoalStatus
from action_msgs.srv import CancelGoal
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

from mirai_base.goto import POINTS_FILE, load_points

PLACES_FILE = os.path.join(get_package_share_directory('mirai_bringup'), 'config', 'places.yaml')
PATROL = os.path.join(get_package_prefix('mirai_base'), 'lib', 'mirai_base', 'patrol')
RESULTS = {GoalStatus.STATUS_SUCCEEDED: 'arrived', GoalStatus.STATUS_CANCELED: 'canceled'}


def load_places(path, points):
    with open(path) as f:
        raw = yaml.safe_load(f).get('places') or {}
    places = {}
    for name, spec in raw.items():
        spec = spec or {}
        if 'point' in spec:
            point = points.get(str(spec['point']).lower())
            places[str(name).lower()] = point[1] if point else None
        elif 'x' in spec and 'y' in spec:
            places[str(name).lower()] = {'x': spec['x'], 'y': spec['y'], 'yaw': spec.get('yaw', 0)}
        else:
            places[str(name).lower()] = None
    return places


class NavBridge(Node):
    def __init__(self):
        super().__init__('nav_bridge')
        self.declare_parameter('host', '0.0.0.0')
        self.declare_parameter('port', 8765)
        self.declare_parameter('points_file', POINTS_FILE)
        self.declare_parameter('places_file', PLACES_FILE)
        self.declare_parameter('home_point', 'home')
        self.declare_parameter('patrol_start_delay', 3.0)
        g = self.get_parameter
        self.host = str(g('host').value)
        self.port = int(g('port').value)
        self.points_file = str(g('points_file').value)
        self.places_file = str(g('places_file').value)
        self.home_point = str(g('home_point').value).lower()
        self.patrol_start_delay = float(g('patrol_start_delay').value)
        self.client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.cancel_client = self.create_client(CancelGoal, 'navigate_to_pose/_action/cancel_goal')
        self.lock = threading.Lock()
        self.command_lock = threading.Lock()
        self.goal_handle = None
        self.patrol = None
        self.mode = 'idle'
        self.target = None
        self.result = None

    def lookup(self, name):
        points = load_points(self.points_file)
        places = load_places(self.places_file, points)
        key = name.strip().lower().replace(' ', '_').replace('-', '_')
        if key in places:
            return key, places[key]
        if key in points:
            return points[key][0], points[key][1]
        return None, None

    def wait(self, future, timeout):
        done = threading.Event()
        future.add_done_callback(lambda _: done.set())
        return done.wait(timeout)

    def send(self, name, p):
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = 'map'
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = float(p['x'])
        goal.pose.pose.position.y = float(p['y'])
        yaw = math.radians(float(p['yaw']))
        goal.pose.pose.orientation.z = math.sin(yaw / 2)
        goal.pose.pose.orientation.w = math.cos(yaw / 2)
        future = self.client.send_goal_async(goal)
        if not self.wait(future, 5.0):
            return False
        handle = future.result()
        if handle is None or not handle.accepted:
            return False
        with self.lock:
            self.goal_handle = handle
            self.mode, self.target, self.result = 'goto', name, None
        handle.get_result_async().add_done_callback(lambda f: self.on_result(handle, name, f))
        self.get_logger().info(f'heading to {name}')
        return True

    def on_result(self, handle, name, future):
        status = future.result().status
        with self.lock:
            if handle is not self.goal_handle:
                return
            self.goal_handle = None
            self.mode = 'idle'
            self.result = RESULTS.get(status, 'failed')
        if self.result == 'arrived':
            self.get_logger().info(f'arrived at {name}')
        elif self.result == 'failed':
            self.get_logger().warn(f'couldnt reach {name}')

    def patrolling(self):
        return self.patrol is not None and self.patrol.poll() is None

    def stop_patrol(self):
        if not self.patrolling():
            self.patrol = None
            return
        try:
            os.killpg(self.patrol.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
        try:
            self.patrol.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(self.patrol.pid, signal.SIGKILL)
            self.patrol.wait()
        self.patrol = None
        self.get_logger().info('patrol off')

    def cancel_all(self):
        with self.lock:
            self.goal_handle = None
        if not self.cancel_client.wait_for_service(timeout_sec=2.0):
            return False
        return self.wait(self.cancel_client.call_async(CancelGoal.Request()), 3.0)

    def goto(self, name):
        key, p = self.lookup(name)
        if key is None:
            return 404, {'error': 'unknown_place', 'place': name}
        if p is None:
            return 404, {'error': 'no_spot', 'place': key}
        if not self.client.server_is_ready():
            return 503, {'error': 'nav_down'}
        self.stop_patrol()
        if not self.send(key, p):
            return 502, {'error': 'goal_rejected', 'place': key}
        return 200, {'ok': True, 'action': 'goto', 'place': key}

    def home(self):
        code, body = self.goto(self.home_point)
        if code == 200:
            body['action'] = 'home'
        return code, body

    def start_patrol(self):
        if not self.client.server_is_ready():
            return 503, {'error': 'nav_down'}
        if self.patrolling():
            return 200, {'ok': True, 'action': 'patrol', 'already': True}
        self.cancel_all()
        self.patrol = subprocess.Popen(
            [PATROL, '--ros-args', '-p', f'start_delay:={self.patrol_start_delay}', '-p', 'home_point:=none'],
            start_new_session=True)
        with self.lock:
            self.mode, self.target, self.result = 'patrol', None, None
        self.get_logger().info('patrol on')
        return 200, {'ok': True, 'action': 'patrol'}

    def stop(self):
        self.stop_patrol()
        canceled = self.cancel_all()
        with self.lock:
            self.mode, self.target, self.result = 'idle', None, 'stopped'
        self.get_logger().info('stopped')
        return 200, {'ok': True, 'action': 'stop', 'canceled': canceled}

    def status(self):
        with self.lock:
            mode = 'patrol' if self.patrolling() else self.mode
            return 200, {'nav': self.client.server_is_ready(), 'mode': mode,
                         'target': self.target, 'result': self.result}

    def places(self):
        points = load_points(self.points_file)
        return 200, {name: p is not None for name, p in load_places(self.places_file, points).items()}


def make_handler(bridge):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            routes = {'/status': bridge.status, '/places': bridge.places}
            if self.path not in routes:
                return self.reply(404, {'error': 'no_route'})
            self.reply(*routes[self.path]())

        def do_POST(self):
            length = int(self.headers.get('Content-Length') or 0)
            try:
                body = json.loads(self.rfile.read(length) or b'{}') if length else {}
            except ValueError:
                return self.reply(400, {'error': 'bad_json'})
            routes = {'/home': bridge.home, '/patrol': bridge.start_patrol, '/stop': bridge.stop}
            if self.path == '/goto':
                place = body.get('place') if isinstance(body, dict) else None
                if not isinstance(place, str) or not place.strip():
                    return self.reply(400, {'error': 'no_place'})
                command = lambda: bridge.goto(place)
            elif self.path in routes:
                command = routes[self.path]
            else:
                return self.reply(404, {'error': 'no_route'})
            try:
                with bridge.command_lock:
                    code, reply = command()
                self.reply(code, reply)
            except Exception as error:
                bridge.get_logger().error(f'bridge oops: {error}')
                self.reply(500, {'error': 'bridge_error'})

        def log_message(self, *_):
            pass

    return Handler


def main():
    rclpy.init()
    node = NavBridge()
    server = ThreadingHTTPServer((node.host, node.port), make_handler(node))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    node.get_logger().info(f'bridge up on {node.port}')
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        server.shutdown()
        node.stop_patrol()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
