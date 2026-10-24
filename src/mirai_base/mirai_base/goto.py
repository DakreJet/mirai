#!/usr/bin/env python3
import math
import os
import sys

import rclpy
import yaml
from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.node import Node

POINTS_FILE = os.path.join(get_package_share_directory('mirai_bringup'),
                           'config', 'standby_points.yaml')


def load_points(path):
    with open(path) as f:
        pts = yaml.safe_load(f)['points']
    return {str(k).lower(): (str(k), v) for k, v in pts.items()}


def print_points(points):
    for name, p in points.values():
        print(f"  {name:5s} x {p['x']:7.2f}  y {p['y']:7.2f}  yaw {p['yaw']:5.0f} deg   {p.get('note', '')}")


class GoTo(Node):
    def __init__(self):
        super().__init__('goto')
        self.client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.last_print = 0.0

    def go(self, name, p):
        if not self.client.wait_for_server(timeout_sec=10.0):
            print('nav not running')
            return False
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = 'map'
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = float(p['x'])
        goal.pose.pose.position.y = float(p['y'])
        yaw = math.radians(float(p['yaw']))
        goal.pose.pose.orientation.z = math.sin(yaw / 2)
        goal.pose.pose.orientation.w = math.cos(yaw / 2)
        print(f'going to {name}')

        send = self.client.send_goal_async(goal, feedback_callback=self.on_feedback)
        rclpy.spin_until_future_complete(self, send)
        self.goal_handle = send.result()
        if not self.goal_handle.accepted:
            print('goal rejected')
            return False
        result = self.goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result)
        status = result.result().status
        if status == GoalStatus.STATUS_SUCCEEDED:
            print(f'arrived at {name}')
            return True
        print(f'couldnt reach {name}')
        return False

    def on_feedback(self, msg):
        now = self.get_clock().now().nanoseconds * 1e-9
        if now - self.last_print >= 3.0:
            self.last_print = now
            print(f'  {msg.feedback.distance_remaining:5.1f} m to go')

    def cancel(self):
        if getattr(self, 'goal_handle', None) is not None:
            rclpy.spin_until_future_complete(self, self.goal_handle.cancel_goal_async(), timeout_sec=3.0)
            print('goal canceled')


def main():
    args = rclpy.utilities.remove_ros_args(sys.argv)[1:]
    points = load_points(POINTS_FILE)
    if not args or args[0].lower() in ('list', '-l', '--list'):
        print('standby points:')
        print_points(points)
        return
    key = args[0].lower()
    if key not in points:
        print(f'no point "{args[0]}"')
        print_points(points)
        sys.exit(1)

    rclpy.init()
    node = GoTo()
    ok = False
    try:
        ok = node.go(*points[key])
    except KeyboardInterrupt:
        node.cancel()
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
