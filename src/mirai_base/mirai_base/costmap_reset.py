#!/usr/bin/env python3
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav2_msgs.srv import ClearEntireCostmap


class CostmapReset(Node):
    def __init__(self):
        super().__init__('costmap_reset')
        self.declare_parameter('delay', 2.0)
        self.delay = float(self.get_parameter('delay').value)

        self.clear_clients = [
            self.create_client(ClearEntireCostmap, name) for name in (
                '/global_costmap/clear_entirely_global_costmap',
                '/local_costmap/clear_entirely_local_costmap')
        ]
        self.timer = None
        self.create_subscription(
            PoseWithCovarianceStamped, '/initialpose', self.on_pose, 10)
        self.get_logger().info('costmap reset up')

    def on_pose(self, _msg):
        if self.timer is not None:
            self.destroy_timer(self.timer)
        self.timer = self.create_timer(self.delay, self.clear)

    def clear(self):
        self.destroy_timer(self.timer)
        self.timer = None
        cleared = []
        for client in self.clear_clients:
            if not client.wait_for_service(timeout_sec=1.0):
                self.get_logger().warn('costmap clear failed')
                continue
            client.call_async(ClearEntireCostmap.Request())
            cleared.append(client.srv_name.split('/')[1])
        if cleared:
            self.get_logger().info('costmaps cleared')


def main():
    rclpy.init()
    node = CostmapReset()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
