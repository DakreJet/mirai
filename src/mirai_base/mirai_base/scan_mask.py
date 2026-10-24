#!/usr/bin/env python3
import math

import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor, ParameterType
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import LaserScan


class ScanMask(Node):

    def __init__(self):
        super().__init__('scan_mask')

        self.declare_parameter('min_valid_range', 0.15)

        self.declare_parameter('enable_angle_mask', False)
        self.declare_parameter('angle_min', -math.pi)
        self.declare_parameter('angle_max', math.pi)

        self.declare_parameter('input_topic', 'scan_raw')
        self.declare_parameter('output_topic', 'scan')
        self.declare_parameter('report_period', 5.0)
        self.declare_parameter(
            'near_arcs_deg', [0.0],
            ParameterDescriptor(type=ParameterType.PARAMETER_DOUBLE_ARRAY))
        self.declare_parameter('near_arc_min_range', 0.0)

        g = self.get_parameter
        self.min_range = float(g('min_valid_range').value)
        self.use_angle = bool(g('enable_angle_mask').value)
        self.a_min = float(g('angle_min').value)
        self.a_max = float(g('angle_max').value)
        self.report_period = float(g('report_period').value)
        arcs = [float(v) for v in g('near_arcs_deg').value]
        self.near_arcs = [(math.radians(arcs[k]), math.radians(arcs[k + 1]))
                          for k in range(0, len(arcs) - 1, 2)]
        self.arc_min_range = float(g('near_arc_min_range').value)
        if not self.near_arcs:
            self.arc_min_range = 0.0

        self.n_scans = 0
        self.n_points = 0
        self.n_near = 0
        self.n_angle = 0
        self.closest_kept = float('inf')

        self.SECTORS = 36
        self.near_hist = [0] * self.SECTORS

        self.pub = self.create_publisher(
            LaserScan, g('output_topic').value, qos_profile_sensor_data)
        self.create_subscription(
            LaserScan, g('input_topic').value,
            self.on_scan, qos_profile_sensor_data)

        if self.report_period > 0.0:
            self.create_timer(self.report_period, self.report)

        if self.use_angle:
            self.get_logger().info('scan mask up')
        else:
            self.get_logger().info('scan mask up')

    def on_scan(self, msg: LaserScan):
        out = LaserScan()
        out.header = msg.header
        out.angle_min = msg.angle_min
        out.angle_max = msg.angle_max
        out.angle_increment = msg.angle_increment
        out.time_increment = msg.time_increment
        out.scan_time = msg.scan_time
        out.range_min = msg.range_min
        out.range_max = msg.range_max

        ranges = list(msg.ranges)
        intensities = list(msg.intensities) if msg.intensities else []
        inf = float('inf')
        n = len(ranges)

        self.n_scans += 1
        self.n_points += n

        for i in range(n):
            r = ranges[i]

            if not (r == r) or r == inf:
                continue

            drop_angle = False
            if self.use_angle:
                a = msg.angle_min + i * msg.angle_increment
                a = math.atan2(math.sin(a), math.cos(a))
                drop_angle = a < self.a_min or a > self.a_max

            in_shell_arc = False
            if r < self.arc_min_range:
                a = msg.angle_min + i * msg.angle_increment
                a = math.atan2(math.sin(a), math.cos(a))
                in_shell_arc = any(lo <= a <= hi for lo, hi in self.near_arcs)

            if drop_angle:
                self.n_angle += 1
            elif r < self.min_range or in_shell_arc:
                self.n_near += 1
                a = msg.angle_min + i * msg.angle_increment
                deg = math.degrees(math.atan2(math.sin(a), math.cos(a)))
                b = int((deg + 180.0) / (360.0 / self.SECTORS))
                self.near_hist[min(self.SECTORS - 1, max(0, b))] += 1
            else:
                if r < self.closest_kept:
                    self.closest_kept = r
                continue

            ranges[i] = inf
            if intensities:
                intensities[i] = 0.0

        out.ranges = ranges
        out.intensities = intensities
        self.pub.publish(out)

    def arcs(self):
        step = 360.0 / self.SECTORS

        beams_per_sector = (self.n_points / self.n_scans) / self.SECTORS
        floor = max(float(self.n_scans), 0.25 * self.n_scans * beams_per_sector)

        busy = [c >= floor for c in self.near_hist]
        if not any(busy):
            return []
        if all(busy):
            return [(-180.0, 180.0, 360.0)]

        first_quiet = busy.index(False)
        runs = []
        start = None
        length = 0
        for k in range(self.SECTORS):
            i = (first_quiet + k) % self.SECTORS
            if busy[i]:
                if start is None:
                    start, length = i, 1
                else:
                    length += 1
            elif start is not None:
                runs.append((start, length))
                start, length = None, 0
        if start is not None:
            runs.append((start, length))

        out = []
        for s, n in runs:
            a = -180.0 + s * step
            w = n * step
            b = a + w
            if b > 180.0:
                b -= 360.0
            out.append((a, b, w))
        return out

    def report(self):
        if self.n_scans == 0:
            self.get_logger().warn('no lidar scans')
            return

        pct_near = 100.0 * self.n_near / max(1, self.n_points)
        per_scan = self.n_near / self.n_scans
        msg = f'dropped {per_scan:.0f}/scan ({pct_near:.1f}%)'
        if self.closest_kept < float('inf'):
            msg += f' | closest {self.closest_kept:.2f} m'

        found = self.arcs()
        if found:
            spans = ', '.join(f'{a:.0f} to {b:.0f}' for a, b, w in found)
            msg += f' | blind {spans} deg'
        self.get_logger().info(msg)

        if len(found) == 1 and pct_near > 2.0:
            a, b, w = found[0]
            if w >= 355.0:
                self.get_logger().warn('lidar fully blind')
            else:
                self.get_logger().info('one blind arc')
        elif not found and self.n_near > self.n_scans:
            self.get_logger().info('just dust probably')
        elif len(found) > 1:
            self.get_logger().info(
                f'is it just me or are there {len(found)} separate blind '
                f'arcs... either the shell has that many gaps or something '
                f'real is sitting close to the lidar')

        if pct_near > 20.0:
            self.get_logger().warn('dropping way too much')

        self.n_scans = self.n_points = self.n_near = self.n_angle = 0
        self.near_hist = [0] * self.SECTORS
        self.closest_kept = float('inf')


def main(args=None):
    rclpy.init(args=args)
    node = ScanMask()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
