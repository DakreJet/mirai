#!/usr/bin/env python3
import math
from collections import deque

import rclpy
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

import numpy as np

from geometry_msgs.msg import PoseStamped, Point
from nav_msgs.msg import OccupancyGrid
from nav2_msgs.action import NavigateToPose, Spin
from std_msgs.msg import String, ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

from tf2_ros import Buffer, TransformListener, LookupException, \
    ConnectivityException, ExtrapolationException


def yaw_to_quaternion(yaw):
    return (0.0, 0.0, math.sin(yaw * 0.5), math.cos(yaw * 0.5))


class FrontierExplorer(Node):

    def __init__(self):
        super().__init__('explore')

        self.declare_parameter('free_threshold', 25)
        self.declare_parameter('min_frontier_cells', 8)
        self.declare_parameter('min_goal_distance', 0.90)

        self.declare_parameter('distance_weight', 0.35)
        self.declare_parameter('size_weight', 2.0)
        self.declare_parameter('turn_weight', 1.2)

        self.declare_parameter('plan_period', 3.0)
        self.declare_parameter('goal_timeout', 90.0)
        self.declare_parameter('blacklist_radius', 0.6)
        self.declare_parameter('spin_at_goal', True)
        self.declare_parameter('spin_angle', 3.14)
        self.declare_parameter('settle_time', 2.0)
        self.declare_parameter('finish_after_empty_cycles', 5)

        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('robot_frame', 'base_footprint')

        g = self.get_parameter
        self.free_thresh = int(g('free_threshold').value)
        self.min_cells = int(g('min_frontier_cells').value)
        self.min_goal_dist = float(g('min_goal_distance').value)
        self.w_dist = float(g('distance_weight').value)
        self.w_turn = float(g('turn_weight').value)
        self.w_size = float(g('size_weight').value)
        self.goal_timeout = float(g('goal_timeout').value)
        self.blacklist_radius = float(g('blacklist_radius').value)
        self.spin_at_goal = bool(g('spin_at_goal').value)
        self.spin_angle = float(g('spin_angle').value)
        self.settle_time = float(g('settle_time').value)
        self.map_frame = g('map_frame').value
        self.robot_frame = g('robot_frame').value

        self.grid = None
        self.blacklist = []
        self.goal_handle = None
        self.goal_sent_at = None
        self.goal_xy = None
        self.busy = False
        self.resume_at = None
        self.done = False
        self.empty_cycles = 0
        self.raw_clusters = 0
        self.small_clusters = 0
        self.last_reasons = []
        self.finish_after = int(g('finish_after_empty_cycles').value)
        self.n_goals = 0
        self.n_failed = 0

        for durability in (DurabilityPolicy.TRANSIENT_LOCAL,
                           DurabilityPolicy.VOLATILE):
            self.create_subscription(
                OccupancyGrid, 'map', self.on_map,
                QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                           durability=durability,
                           history=HistoryPolicy.KEEP_LAST, depth=1))

        self.marker_pub = self.create_publisher(
            MarkerArray, 'explore/frontiers', 10)
        self.status_pub = self.create_publisher(String, 'explore/status', 10)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.nav = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.spin = ActionClient(self, Spin, 'spin')

        self.create_timer(float(g('plan_period').value), self.tick)
        self.create_timer(1.0, self.watchdog)

        self.get_logger().info('explorer up')

    def on_map(self, msg):
        self.grid = msg

    def status(self, text):
        self.status_pub.publish(String(data=text))

    def robot_pose(self):
        try:
            t = self.tf_buffer.lookup_transform(
                self.map_frame, self.robot_frame, rclpy.time.Time(),
                timeout=Duration(seconds=0.3))
        except (LookupException, ConnectivityException,
                ExtrapolationException):
            self.get_logger().warn('no tf yet', throttle_duration_sec=5.0)
            return None
        q = t.transform.rotation
        yaw = 2.0 * math.atan2(q.z, q.w)
        return (t.transform.translation.x, t.transform.translation.y, yaw)

    def find_frontiers(self, grid, rx=None, ry=None):
        info = grid.info
        w, h = info.width, info.height
        if w == 0 or h == 0:
            return []

        data = np.asarray(grid.data, dtype=np.int16).reshape(h, w)

        known_free = (data >= 0) & (data < self.free_thresh)
        unknown = (data < 0)

        touch = np.zeros_like(unknown)
        touch[1:, :] |= unknown[:-1, :]
        touch[:-1, :] |= unknown[1:, :]
        touch[:, 1:] |= unknown[:, :-1]
        touch[:, :-1] |= unknown[:, 1:]
        frontier = known_free & touch

        ys, xs = np.nonzero(frontier)
        if len(xs) == 0:
            return []

        cells = set(zip(xs.tolist(), ys.tolist()))
        res = info.resolution
        ox = info.origin.position.x
        oy = info.origin.position.y

        out = []
        self.raw_clusters = 0
        self.small_clusters = 0
        unvisited = set(cells)
        while unvisited:
            seed = unvisited.pop()
            cluster = [seed]
            queue = deque([seed])
            while queue:
                cx, cy = queue.popleft()
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        n = (cx + dx, cy + dy)
                        if n in unvisited:
                            unvisited.discard(n)
                            cluster.append(n)
                            queue.append(n)

            self.raw_clusters += 1
            if len(cluster) < self.min_cells:
                self.small_clusters += 1
                continue

            arr = np.array(cluster, dtype=np.float64)
            mx, my = arr[:, 0].mean(), arr[:, 1].mean()

            d2 = (arr[:, 0] - mx) ** 2 + (arr[:, 1] - my) ** 2
            order = np.argsort(d2)
            pick_idx = int(order[0])
            if rx is not None:
                for k in order:
                    wx = ox + (cluster[int(k)][0] + 0.5) * res
                    wy = oy + (cluster[int(k)][1] + 0.5) * res
                    if math.hypot(wx - rx, wy - ry) >= self.min_goal_dist:
                        pick_idx = int(k)
                        break
            bx, by = cluster[pick_idx]

            ux = uy = 0.0
            for (fx, fy) in cluster:
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = fx + dx, fy + dy
                    if 0 <= nx < w and 0 <= ny < h and unknown[ny, nx]:
                        ux += dx
                        uy += dy
            norm = math.hypot(ux, uy)
            if norm < 1e-6:
                ux, uy = 1.0, 0.0
            else:
                ux, uy = ux / norm, uy / norm

            out.append((len(cluster),
                        ox + (bx + 0.5) * res,
                        oy + (by + 0.5) * res,
                        ux, uy))
        return out

    def blacklisted(self, x, y):
        for (bx, by) in self.blacklist:
            if math.hypot(x - bx, y - by) < self.blacklist_radius:
                return True
        return False

    def choose(self, frontiers, rx, ry, ryaw=0.0):
        best = None
        best_score = -1e18
        why = []
        for (size, x, y, ux, uy) in frontiers:
            d = math.hypot(x - rx, y - ry)
            if d < self.min_goal_dist:
                why.append(f'{size}c@({x:+.2f},{y:+.2f}) {d:.2f}m UNDERFOOT')
                continue
            if self.blacklisted(x, y):
                why.append(f'{size}c@({x:+.2f},{y:+.2f}) {d:.2f}m blacklisted')
                continue
            bearing = math.atan2(y - ry, x - rx)
            turn = abs(math.atan2(math.sin(bearing - ryaw),
                                  math.cos(bearing - ryaw)))
            score = (self.w_size * math.log(float(size))
                     - self.w_dist * d
                     - self.w_turn * turn)
            why.append(f'{size}c@({x:+.2f},{y:+.2f}) {d:.2f}m '
                       f'turn {math.degrees(turn):.0f}deg score {score:+.2f}')
            if score > best_score:
                best_score = score
                best = (size, x, y, ux, uy, d)
        self.last_reasons = why
        return best

    def tick(self):
        if self.done or self.busy:
            return
        if self.resume_at is not None:
            if self.get_clock().now() < self.resume_at:
                return
            self.resume_at = None
        if self.grid is None:
            self.get_logger().warn('no map yet', throttle_duration_sec=5.0)
            return

        here = self.robot_pose()
        if here is None:
            return
        rx, ry, ryaw = here

        frontiers = self.find_frontiers(self.grid, rx, ry)
        pick = self.choose(frontiers, rx, ry, ryaw)
        self.publish_markers(frontiers, pick)

        self.get_logger().info(
            f'{len(frontiers)} frontiers | '
            + (f'going to ({pick[1]:+.1f}, {pick[2]:+.1f})'
               if pick else 'nothing worth it'),
            throttle_duration_sec=5.0)
        if self.last_reasons:
            self.get_logger().info('  candidates: ' + ' ; '.join(self.last_reasons),
                                   throttle_duration_sec=5.0)

        if pick is None:
            self.empty_cycles += 1
            if self.empty_cycles < self.finish_after:
                self.get_logger().info(
                    f'nothing reachable {self.empty_cycles}/{self.finish_after}')
                self.status('looking')
                return
            if frontiers:
                self.get_logger().info('all blacklisted, stopping')
            else:
                self.get_logger().info('all mapped')
            self.status('finished')
            self.get_logger().info(
                f'done, {self.n_goals} goals, {self.n_failed} failed')
            self.done = True
            return

        self.empty_cycles = 0
        size, x, y, ux, uy, d = pick
        self.send_goal(x, y, ux, uy, size, d)

    def send_goal(self, x, y, ux, uy, size, d):
        if not self.nav.wait_for_server(timeout_sec=2.0):
            self.get_logger().warn('nav2 not up', throttle_duration_sec=10.0)
            return

        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = self.map_frame
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = x
        goal.pose.pose.position.y = y
        qx, qy, qz, qw = yaw_to_quaternion(math.atan2(uy, ux))
        goal.pose.pose.orientation.x = qx
        goal.pose.pose.orientation.y = qy
        goal.pose.pose.orientation.z = qz
        goal.pose.pose.orientation.w = qw

        self.busy = True
        self.goal_xy = (x, y)
        self.goal_sent_at = self.get_clock().now()
        self.n_goals += 1
        self.get_logger().info(f'goal {self.n_goals}: ({x:+.1f}, {y:+.1f})')
        self.status(f'driving to ({x:.2f}, {y:.2f})')

        self.nav.send_goal_async(goal).add_done_callback(self.on_goal_response)

    def on_goal_response(self, future):
        handle = future.result()
        if not handle.accepted:
            self.get_logger().warn('goal rejected')
            self.fail_goal()
            return
        self.goal_handle = handle
        handle.get_result_async().add_done_callback(self.on_goal_result)

    def on_goal_result(self, future):
        status = future.result().status
        self.goal_handle = None
        if status == 4:
            self.get_logger().info('arrived')
            if self.spin_at_goal:
                self.do_spin()
            else:
                self.finish_goal()
        else:
            self.get_logger().warn('goal failed, skipping')
            self.fail_goal()

    def do_spin(self):
        if not self.spin.wait_for_server(timeout_sec=2.0):
            self.get_logger().warn('no spin, skipping')
            self.finish_goal()
            return
        goal = Spin.Goal()
        goal.target_yaw = self.spin_angle
        self.status('spinning to sweep the blind arc')
        self.spin.send_goal_async(goal).add_done_callback(self.on_spin_response)

    def on_spin_response(self, future):
        handle = future.result()
        if not handle.accepted:
            self.finish_goal()
            return
        handle.get_result_async().add_done_callback(lambda f: self.finish_goal())

    def finish_goal(self):
        self.resume_at = self.get_clock().now() + \
            Duration(seconds=self.settle_time)
        self.busy = False
        self.goal_sent_at = None

    def fail_goal(self):
        if self.goal_xy is not None:
            self.blacklist.append(self.goal_xy)
        self.n_failed += 1
        self.finish_goal()

    def watchdog(self):
        if not self.busy or self.goal_sent_at is None:
            return
        age = (self.get_clock().now() - self.goal_sent_at).nanoseconds * 1e-9
        if age > self.goal_timeout:
            self.get_logger().warn('goal timed out')
            if self.goal_handle is not None:
                self.goal_handle.cancel_goal_async()
                self.goal_handle = None
            self.fail_goal()

    def publish_markers(self, frontiers, pick):
        arr = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)

        for i, (size, x, y, ux, uy) in enumerate(frontiers):
            m = Marker()
            m.header.frame_id = self.map_frame
            m.header.stamp = self.get_clock().now().to_msg()
            m.ns = 'frontiers'
            m.id = i
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position = Point(x=x, y=y, z=0.1)
            m.pose.orientation.w = 1.0
            chosen = pick is not None and abs(x - pick[1]) < 1e-9 \
                and abs(y - pick[2]) < 1e-9
            s = 0.35 if chosen else 0.18
            m.scale.x = m.scale.y = m.scale.z = s
            m.color = ColorRGBA(r=0.1, g=1.0, b=0.2, a=0.9) if chosen \
                else ColorRGBA(r=0.2, g=0.5, b=1.0, a=0.6)
            arr.markers.append(m)

            a = Marker()
            a.header = m.header
            a.ns = 'frontier_dir'
            a.id = i
            a.type = Marker.ARROW
            a.action = Marker.ADD
            a.scale.x = 0.04
            a.scale.y = 0.08
            a.scale.z = 0.0
            a.color = m.color
            a.points = [Point(x=x, y=y, z=0.1),
                        Point(x=x + ux * 0.5, y=y + uy * 0.5, z=0.1)]
            a.pose.orientation.w = 1.0
            arr.markers.append(a)

        self.marker_pub.publish(arr)

    def shutdown(self):
        if self.goal_handle is not None:
            self.get_logger().info('cancelling goal')
            self.goal_handle.cancel_goal_async()


def main(args=None):
    rclpy.init(args=args)
    node = FrontierExplorer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
