#!/usr/bin/env python3
import math
import random
import signal
import time

import rclpy
from action_msgs.msg import GoalStatus, GoalStatusArray
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from tf2_ros import Buffer, TransformListener

from mirai_base.goto import POINTS_FILE, load_points

ACTIVE = (GoalStatus.STATUS_ACCEPTED, GoalStatus.STATUS_EXECUTING, GoalStatus.STATUS_CANCELING)


class Patrol(Node):
    def __init__(self):
        super().__init__('patrol')
        self.declare_parameter('points_file', POINTS_FILE)
        self.declare_parameter('order', [''])
        self.declare_parameter('skip', ['B'])
        self.declare_parameter('home_point', 'C')
        self.declare_parameter('idle_min', 30.0)
        self.declare_parameter('idle_max', 60.0)
        self.declare_parameter('start_delay', 20.0)
        self.declare_parameter('fail_wait', 5.0)
        self.declare_parameter('resume_wait', 10.0)
        self.declare_parameter('home_timeout', 240.0)
        g = self.get_parameter
        self.idle_min = float(g('idle_min').value)
        self.idle_max = float(g('idle_max').value)
        self.start_delay = float(g('start_delay').value)
        self.fail_wait = float(g('fail_wait').value)
        self.resume_wait = float(g('resume_wait').value)
        self.home_timeout = float(g('home_timeout').value)

        points = load_points(g('points_file').value)
        self.skip = {str(n).lower() for n in g('skip').value if n} | {'home'}
        self.route = self.make_route(points, [o for o in g('order').value if o])
        self.home = points.get(str(g('home_point').value).lower())
        self.client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.goal_handle = None
        self.our_ids = set()
        self.foreign_since = None
        self.last_status = None
        self.stopping = False
        self.forced = False
        self.create_subscription(GoalStatusArray, 'navigate_to_pose/_action/status', self.on_status, 10)
        self.get_logger().info('patrol up: ' + ' -> '.join(name for name, _ in self.route))

    def make_route(self, points, order):
        if order:
            return [points[o.lower()] for o in order if o.lower() in points]
        route, seen = [], set()
        for name, p in points.values():
            key = (round(float(p['x']), 2), round(float(p['y']), 2))
            if key in seen or name.lower() in self.skip:
                continue
            seen.add(key)
            route.append((name, p))
        return route

    def on_signal(self, *_):
        if self.stopping:
            self.forced = True
        self.stopping = True

    def on_status(self, msg):
        self.last_status = msg
        foreign = any(s.status in ACTIVE and bytes(s.goal_info.goal_id.uuid) not in self.our_ids
                      for s in msg.status_list)
        if foreign and self.foreign_since is None:
            self.foreign_since = time.monotonic()
        elif not foreign:
            self.foreign_since = None

    def spin_until(self, done, timeout=None, stop_on=lambda: False):
        end = None if timeout is None else time.monotonic() + timeout
        while rclpy.ok() and not done() and not stop_on():
            if end is not None and time.monotonic() >= end:
                return False
            rclpy.spin_once(self, timeout_sec=0.2)
        return done()

    def wait(self, seconds):
        end = time.monotonic() + seconds
        self.spin_until(lambda: time.monotonic() >= end, stop_on=lambda: self.stopping)

    def someone_else_driving(self):
        return self.foreign_since is not None

    def wait_for_free_nav(self):
        if not self.someone_else_driving():
            return
        self.get_logger().info('someone else driving')
        self.spin_until(lambda: not self.someone_else_driving(), stop_on=lambda: self.stopping)
        self.wait(self.resume_wait)
        if not self.stopping:
            self.get_logger().info('back to patrol')

    def robot_xy(self):
        try:
            t = self.tf.lookup_transform('map', 'base_footprint', rclpy.time.Time())
            return t.transform.translation.x, t.transform.translation.y
        except Exception:
            return None

    def wait_for_nav(self):
        self.get_logger().info('waiting for nav')
        while rclpy.ok() and not self.stopping and not self.client.wait_for_server(timeout_sec=1.0):
            rclpy.spin_once(self, timeout_sec=0.1)
        self.spin_until(lambda: self.robot_xy() is not None, stop_on=lambda: self.stopping)
        if self.stopping:
            return
        self.get_logger().info('nav up, starting in %.0fs' % self.start_delay)
        self.wait(self.start_delay)

    def nearest_index(self):
        xy = self.robot_xy()
        if xy is None:
            return 0
        d = [math.hypot(float(p['x']) - xy[0], float(p['y']) - xy[1]) for _, p in self.route]
        return d.index(min(d))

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
        if not self.spin_until(future.done, timeout=10.0):
            return None
        handle = future.result()
        if handle is None or not handle.accepted:
            return None
        self.goal_handle = handle
        self.our_ids.add(bytes(handle.goal_id.uuid))
        if self.last_status is not None:
            self.on_status(self.last_status)
        return handle.get_result_async()

    def go(self, name, p):
        self.get_logger().info(f'heading to {name}')
        result = self.send(name, p)
        if result is None:
            return False
        self.spin_until(result.done, stop_on=lambda: self.stopping)
        if not result.done():
            return False
        self.goal_handle = None
        self.wait(0.5)
        return result.result().status == GoalStatus.STATUS_SUCCEEDED

    def cancel(self):
        if self.goal_handle is not None:
            future = self.goal_handle.cancel_goal_async()
            self.spin_until(future.done, timeout=3.0)
            self.goal_handle = None

    def go_home(self):
        self.cancel()
        if self.home is None or self.forced:
            return
        name, p = self.home
        if self.someone_else_driving():
            self.get_logger().info('someone else driving, not going home')
            return
        if not self.client.server_is_ready():
            self.get_logger().warn('nav gone, cant go home')
            return
        self.get_logger().info(f'going home to {name}')
        result = self.send(name, p)
        if result is None:
            self.get_logger().warn('couldnt go home')
            return
        self.spin_until(result.done, timeout=self.home_timeout, stop_on=lambda: self.forced)
        if result.done() and result.result().status == GoalStatus.STATUS_SUCCEEDED:
            self.goal_handle = None
            self.get_logger().info(f'home at {name}, bye')
        else:
            self.cancel()
            self.get_logger().warn('ok ok stopping here' if self.forced else 'couldnt go home')

    def run(self):
        if not self.route:
            self.get_logger().error('no points to patrol')
            return
        self.wait_for_nav()
        if self.stopping:
            return
        i = self.nearest_index()
        while rclpy.ok() and not self.stopping:
            self.wait_for_free_nav()
            if self.stopping:
                break
            name, p = self.route[i]
            if self.go(name, p):
                idle = random.uniform(self.idle_min, self.idle_max)
                self.get_logger().info(f'chilling {idle:.0f}s at {name}')
                self.wait(idle)
            elif self.stopping or self.someone_else_driving():
                continue
            else:
                self.get_logger().warn(f'couldnt reach {name}')
                self.wait(self.fail_wait)
            i = (i + 1) % len(self.route)
        self.go_home()


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Patrol()
    signal.signal(signal.SIGINT, node.on_signal)
    signal.signal(signal.SIGTERM, node.on_signal)
    try:
        node.run()
    finally:
        node.cancel()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
