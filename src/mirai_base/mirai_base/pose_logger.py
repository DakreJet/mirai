#!/usr/bin/env python3
import csv
import math
import os
from datetime import datetime

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener

HEADER = ['run_id', 'wall_time', 't', 'x', 'y', 'yaw_deg', 'dist_m', 'waypoint']


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class PoseLogger(Node):

    def __init__(self):
        super().__init__('pose_logger')
        self.declare_parameter('log_file', '~/mirai_logs/pose_log.csv')
        self.declare_parameter('global_frame', 'map')
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('rate_hz', 5.0)
        self.declare_parameter('min_move_m', 0.02)
        self.declare_parameter('min_turn_deg', 2.0)
        self.declare_parameter('waypoint_spacing_m', 0.5)

        p = self.get_parameter
        self.global_frame = p('global_frame').value
        self.base_frame = p('base_frame').value
        self.min_move = p('min_move_m').value
        self.min_turn = math.radians(p('min_turn_deg').value)
        self.wp_spacing = p('waypoint_spacing_m').value

        path = os.path.expanduser(p('log_file').value)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        new_file = not os.path.exists(path) or os.path.getsize(path) == 0
        self.file = open(path, 'a', newline='')
        self.csv = csv.writer(self.file, lineterminator='\n')
        if new_file:
            self.csv.writerow(HEADER)
            self.file.flush()

        self.run_id = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        self.start = None
        self.last = None
        self.last_wp = None
        self.dist = 0.0
        self.rows = 0

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_timer(1.0 / p('rate_hz').value, self.tick)
        self.get_logger().info(f'logging to {path}')

    def tick(self):
        try:
            tf = self.tf_buffer.lookup_transform(
                self.global_frame, self.base_frame, Time())
        except Exception:
            self.get_logger().warn('no tf yet', throttle_duration_sec=5.0)
            return

        x = tf.transform.translation.x
        y = tf.transform.translation.y
        yaw = yaw_from_quat(tf.transform.rotation)

        if self.last is not None:
            lx, ly, lyaw = self.last
            step = math.hypot(x - lx, y - ly)
            turn = abs(math.atan2(math.sin(yaw - lyaw), math.cos(yaw - lyaw)))
            if step < self.min_move and turn < self.min_turn:
                return
            self.dist += step

        now = datetime.now()
        if self.start is None:
            self.start = now

        waypoint = 0
        if self.last_wp is None or \
                math.hypot(x - self.last_wp[0], y - self.last_wp[1]) >= self.wp_spacing:
            waypoint = 1
            self.last_wp = (x, y)

        self.csv.writerow([
            self.run_id,
            now.isoformat(timespec='milliseconds'),
            f'{(now - self.start).total_seconds():.2f}',
            f'{x:.3f}', f'{y:.3f}', f'{math.degrees(yaw):.1f}',
            f'{self.dist:.3f}', waypoint,
        ])
        self.file.flush()
        self.last = (x, y, yaw)
        self.rows += 1

    def close(self):
        self.file.close()
        self.get_logger().info(f'run {self.run_id} done, {self.dist:.1f} m')


def main():
    rclpy.init()
    node = PoseLogger()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
