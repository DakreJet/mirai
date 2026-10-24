#!/usr/bin/env python3
# V <left_rpm> <right_rpm>   closed loop speed
# P <left_pwm> <right_pwm>   open loop
# S                          stop
# Z                          zero ticks, clear faults
# D <ms>
# E
# T <ticks_l> <ticks_r> <rpm_l> <rpm_r> <pwm_l> <pwm_r> <flags> <gyro_dps> <heading_deg>
# # <text>
# flags: 1 L stalled, 2 R stalled, 4 braking, 8 deadman,
#        16 L hall-dir fault, 32 R hall-dir fault, 64 L stall fault, 128 R stall fault,
#        256 gyro ok, 512 L overspeed fault, 1024 R overspeed fault
import math
import threading
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

import serial

from geometry_msgs.msg import Quaternion, TransformStamped, Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Int64, String
from tf2_ros import TransformBroadcaster


TELEM_PREFIX = 'T'
TELEM_FIELDS = 10

FLAG_STALL_L     = 0x01
FLAG_STALL_R     = 0x02
FLAG_BRAKING     = 0x04
FLAG_DEADMAN     = 0x08
FLAG_HALLDIR_L   = 0x10
FLAG_HALLDIR_R   = 0x20
FLAG_STALLCUT_L  = 0x40
FLAG_STALLCUT_R  = 0x80
FLAG_GYRO_OK     = 0x100
FLAG_OVERSPEED_L = 0x200
FLAG_OVERSPEED_R = 0x400

FAULT_MASK = (FLAG_HALLDIR_L | FLAG_HALLDIR_R | FLAG_STALLCUT_L | FLAG_STALLCUT_R
              | FLAG_OVERSPEED_L | FLAG_OVERSPEED_R)


def yaw_to_quaternion(yaw: float) -> Quaternion:
    q = Quaternion()
    q.x = 0.0
    q.y = 0.0
    q.z = math.sin(yaw * 0.5)
    q.w = math.cos(yaw * 0.5)
    return q


class SerialLink:
    def __init__(self, port, baud, logger, debug=False):
        self.logger = logger
        self.port = port
        self.baud = baud
        self.debug = debug
        self.ser = None
        self.running = False
        self._lock = threading.Lock()
        self._latest = None
        self._seq = 0
        self._thread = None
        self.bad_count = 0
        self.rx_count = 0
        self.tx_count = 0

    def start(self) -> bool:
        try:
            self.ser = serial.Serial(self.port, self.baud, timeout=0.05)
        except serial.SerialException:
            self.logger.fatal(f'cant open {self.port}')
            return False

        time.sleep(2.0)
        self.ser.reset_input_buffer()

        self.running = True
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()
        self.logger.info('serial open')
        return True

    def stop(self):
        self.running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self.ser is not None and self.ser.is_open:
            self.ser.close()

    def send(self, text: str):
        if self.ser is None or not self.ser.is_open:
            self.logger.error('port not open')
            return
        try:
            self.ser.write((text + '\n').encode('ascii'))
            self.tx_count += 1
            if self.debug:
                self.logger.info(f'TX -> {text}')
        except serial.SerialException:
            self.logger.warn('serial write failed')

    def latest(self):
        with self._lock:
            return self._latest, self._seq

    def _read_loop(self):
        while self.running:
            raw = ''
            try:
                if self.ser.in_waiting <= 0:
                    time.sleep(0.001)
                    continue

                raw = self.ser.readline().decode('ascii', errors='ignore').strip()
                if not raw:
                    continue

                if self.debug:
                    self.logger.info(f'RX <- {raw}')

                if not raw.startswith(TELEM_PREFIX + ' '):
                    if raw.startswith('#'):
                        self.logger.info(f'[fw] {raw[1:].strip()}')
                    continue

                parts = raw.split()
                if len(parts) != TELEM_FIELDS:
                    self.bad_count += 1
                    if self.bad_count % 50 == 1:
                        self.logger.warn(f'wrong firmware? {len(parts)} fields')
                    continue

                sample = (
                    int(parts[1]), int(parts[2]),
                    float(parts[3]), float(parts[4]),
                    int(parts[5]), int(parts[6]),
                    int(parts[7]),
                    float(parts[8]),
                    float(parts[9]),
                )
                self.rx_count += 1
                with self._lock:
                    self._latest = sample
                    self._seq += 1

            except (ValueError, UnicodeDecodeError):
                self.bad_count += 1
                if self.bad_count % 50 == 1:
                    self.logger.warn('garbled telemetry')
                continue
            except serial.SerialException:
                self.logger.error('serial read failed')
                self.running = False
            except Exception:
                self.logger.warn('serial hiccup')
                time.sleep(0.01)


class MiraiBase(Node):

    def __init__(self):
        super().__init__('mirai_base')

        self.declare_parameter('port', '')
        self.declare_parameter('baud', 115200)

        self.declare_parameter('counts_per_rev', 90.0)
        self.declare_parameter('wheel_diameter', 0.165)
        self.declare_parameter('wheel_separation', 0.435)

        self.declare_parameter('max_linear_vel', 0.8)
        self.declare_parameter('max_angular_vel', 1.5)
        self.declare_parameter('max_wheel_rpm', 500.0)
        self.declare_parameter('min_wheel_rpm', 45.0)

        self.declare_parameter('cmd_vel_topic', 'cmd_vel')
        self.declare_parameter('cmd_timeout', 0.6)
        self.declare_parameter('heartbeat_period', 0.1)
        self.declare_parameter('firmware_deadman_ms', 1000)

        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('base_frame', 'base_footprint')
        self.declare_parameter('publish_tf', True)
        self.declare_parameter('publish_joint_states', True)

        self.declare_parameter('odom_rate', 50.0)
        self.declare_parameter('max_dt', 0.25)
        self.declare_parameter('debug_serial', False)
        self.declare_parameter('auto_clear_faults', True)

        self.declare_parameter('publish_imu', True)
        self.declare_parameter('imu_topic', 'imu/data')
        self.declare_parameter('imu_frame', 'imu_link')
        self.declare_parameter('imu_angular_variance', 0.0004)
        self.declare_parameter('imu_yaw_variance', 1.0)

        g = self.get_parameter
        self.counts_per_rev = g('counts_per_rev').value
        self.wheel_diameter = g('wheel_diameter').value
        self.wheel_separation = g('wheel_separation').value
        self.max_lin = g('max_linear_vel').value
        self.max_ang = g('max_angular_vel').value
        self.max_rpm = g('max_wheel_rpm').value
        self.min_wheel_rpm = float(g('min_wheel_rpm').value)
        self.cmd_timeout = g('cmd_timeout').value
        self.odom_frame = g('odom_frame').value
        self.base_frame = g('base_frame').value
        self.publish_tf = g('publish_tf').value
        self.publish_joints = g('publish_joint_states').value
        self.max_dt = g('max_dt').value
        self.auto_clear = g('auto_clear_faults').value
        self.publish_imu = g('publish_imu').value
        self.imu_frame = g('imu_frame').value
        self.imu_ang_var = float(g('imu_angular_variance').value)
        self.imu_yaw_var = float(g('imu_yaw_variance').value)

        port = g('port').value
        if not port:
            self.get_logger().fatal('no serial port set')
            raise SystemExit(1)

        self.metres_per_tick = (math.pi * self.wheel_diameter) / self.counts_per_rev
        self.wheel_circumference = math.pi * self.wheel_diameter

        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0

        self.prev_ticks_l = None
        self.prev_ticks_r = None
        self.last_odom_time = None

        self.wheel_pos_l = 0.0
        self.wheel_pos_r = 0.0

        self.last_cmd_time = self.get_clock().now()
        self.last_rpm = (0.0, 0.0)
        self.stop_sent = False
        self.last_flags = 0
        self.last_pwm = (0, 0)
        self.fault_since = None
        self.last_seq = -1
        self.min_rpm_warned = False
        self.gyro_warned = False
        self.gyro_seen = False

        self.link = SerialLink(port, g('baud').value, self.get_logger(),
                               debug=bool(g('debug_serial').value))
        if not self.link.start():
            raise SystemExit(1)

        fw_deadman = int(g('firmware_deadman_ms').value)
        self.link.send(f'D {fw_deadman}')

        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                         history=HistoryPolicy.KEEP_LAST, depth=10)

        self.odom_pub = self.create_publisher(Odometry, 'odom', qos)
        self.tf_broadcaster = TransformBroadcaster(self)

        self.ticks_l_pub = self.create_publisher(Int64, 'ticks_left', 10)
        self.ticks_r_pub = self.create_publisher(Int64, 'ticks_right', 10)
        self.fault_pub = self.create_publisher(String, 'base_fault', 10)

        if self.publish_joints:
            self.joint_pub = self.create_publisher(JointState, 'joint_states', 10)

        if self.publish_imu:
            self.imu_pub = self.create_publisher(Imu, g('imu_topic').value, qos)

        self.create_subscription(
            Twist, g('cmd_vel_topic').value, self.on_cmd_vel, 10)

        self.create_timer(1.0 / float(g('odom_rate').value), self.update)
        self.create_timer(float(g('heartbeat_period').value), self.heartbeat)
        self.create_timer(0.1, self.watchdog)
        self.create_timer(5.0, self.link_report)

        self.get_logger().info('base up')

    def on_cmd_vel(self, msg: Twist):
        self.last_cmd_time = self.get_clock().now()
        self.stop_sent = False

        v = float(msg.linear.x)
        w = float(msg.angular.z)

        if any(math.isnan(k) or math.isinf(k) for k in (v, w)):
            self.get_logger().warn('bad cmd_vel')
            return

        v = max(-self.max_lin, min(self.max_lin, v))
        w = max(-self.max_ang, min(self.max_ang, w))

        v_l = v - (w * self.wheel_separation / 2.0)
        v_r = v + (w * self.wheel_separation / 2.0)

        rpm_l = (v_l / self.wheel_circumference) * 60.0
        rpm_r = (v_r / self.wheel_circumference) * 60.0

        rpm_l = max(-self.max_rpm, min(self.max_rpm, rpm_l))
        rpm_r = max(-self.max_rpm, min(self.max_rpm, rpm_r))

        rpm_l, rpm_r = self.apply_min_rpm(rpm_l, rpm_r)

        self.last_rpm = (rpm_l, rpm_r)
        self.link.send(f'V {rpm_l:.2f} {rpm_r:.2f}')

    def apply_min_rpm(self, rpm_l, rpm_r):
        floor = self.min_wheel_rpm
        if floor <= 0.0:
            return rpm_l, rpm_r

        biggest = max(abs(rpm_l), abs(rpm_r))
        if biggest <= 0.01:
            return 0.0, 0.0
        if biggest >= floor:
            return rpm_l, rpm_r

        scale = floor / biggest
        if not self.min_rpm_warned:
            self.min_rpm_warned = True
            self.get_logger().warn(f'too slow, boosting {scale:.1f}x')
        return rpm_l * scale, rpm_r * scale

    def heartbeat(self):
        if self.stop_sent:
            self.link.send('V 0 0')
            return
        l, r = self.last_rpm
        self.link.send(f'V {l:.2f} {r:.2f}')

    def watchdog(self):
        age = (self.get_clock().now() - self.last_cmd_time).nanoseconds * 1e-9
        if age > self.cmd_timeout and not self.stop_sent:
            self.last_rpm = (0.0, 0.0)
            self.link.send('V 0 0')
            self.stop_sent = True

    def link_report(self):
        self.get_logger().info(
            f'link tx {self.link.tx_count} rx {self.link.rx_count} '
            f'bad {self.link.bad_count} rpm {self.last_rpm[0]:.0f} '
            f'{self.last_rpm[1]:.0f}')

    def update(self):
        sample, seq = self.link.latest()
        if sample is None:
            return

        (ticks_l, ticks_r, rpm_l, rpm_r, pwm_l, pwm_r, flags,
         gyro_dps, heading_deg) = sample

        if flags != self.last_flags:
            self.report_flags(flags)
            self.last_flags = flags
        self.last_pwm = (pwm_l, pwm_r)
        self.handle_faults(flags)

        self.ticks_l_pub.publish(Int64(data=ticks_l))
        self.ticks_r_pub.publish(Int64(data=ticks_r))

        now = self.get_clock().now()

        fresh = seq != self.last_seq
        self.last_seq = seq
        if fresh:
            self.publish_imu_msg(now.to_msg(), flags, gyro_dps, heading_deg)

        if self.prev_ticks_l is None:
            self.prev_ticks_l = ticks_l
            self.prev_ticks_r = ticks_r
            self.last_odom_time = now
            return

        dt = (now - self.last_odom_time).nanoseconds * 1e-9
        if dt <= 0.0:
            return
        if dt > self.max_dt:
            self.prev_ticks_l = ticks_l
            self.prev_ticks_r = ticks_r
            self.last_odom_time = now
            self.get_logger().warn(f'odom gap {dt:.2f}s')
            return

        d_ticks_l = ticks_l - self.prev_ticks_l
        d_ticks_r = ticks_r - self.prev_ticks_r
        self.prev_ticks_l = ticks_l
        self.prev_ticks_r = ticks_r
        self.last_odom_time = now

        d_left = d_ticks_l * self.metres_per_tick
        d_right = d_ticks_r * self.metres_per_tick

        d_dist = (d_right + d_left) / 2.0
        d_theta = (d_right - d_left) / self.wheel_separation

        theta_mid = self.yaw + d_theta * 0.5
        self.x += d_dist * math.cos(theta_mid)
        self.y += d_dist * math.sin(theta_mid)
        self.yaw = math.atan2(math.sin(self.yaw + d_theta),
                              math.cos(self.yaw + d_theta))

        v_est = d_dist / dt
        w_est = d_theta / dt

        self.wheel_pos_l += (d_ticks_l / self.counts_per_rev) * 2.0 * math.pi
        self.wheel_pos_r += (d_ticks_r / self.counts_per_rev) * 2.0 * math.pi

        stamp = now.to_msg()
        q = yaw_to_quaternion(self.yaw)

        self.publish_odom(stamp, q, v_est, w_est)
        if self.publish_tf:
            self.publish_transform(stamp, q)
        if self.publish_joints:
            self.publish_joint_states(stamp, rpm_l, rpm_r)

    def publish_odom(self, stamp, q, v_est, w_est):
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = self.odom_frame
        odom.child_frame_id = self.base_frame

        odom.pose.pose.position.x = self.x
        odom.pose.pose.position.y = self.y
        odom.pose.pose.position.z = 0.0
        odom.pose.pose.orientation = q

        odom.pose.covariance[0] = 0.02
        odom.pose.covariance[7] = 0.02
        odom.pose.covariance[14] = 99999.0
        odom.pose.covariance[21] = 99999.0
        odom.pose.covariance[28] = 99999.0
        odom.pose.covariance[35] = 0.08

        odom.twist.twist.linear.x = v_est
        odom.twist.twist.angular.z = w_est
        odom.twist.covariance[0] = 0.02
        odom.twist.covariance[35] = 0.25

        self.odom_pub.publish(odom)

    def publish_imu_msg(self, stamp, flags, gyro_dps, heading_deg):
        if not self.publish_imu:
            return

        if not (flags & FLAG_GYRO_OK):
            if not self.gyro_warned:
                self.gyro_warned = True
                self.get_logger().error('no gyro found')
            return

        if not self.gyro_seen:
            self.gyro_seen = True
            self.get_logger().info('gyro alive')

        imu = Imu()
        imu.header.stamp = stamp
        imu.header.frame_id = self.imu_frame

        imu.orientation = yaw_to_quaternion(math.radians(heading_deg))
        imu.orientation_covariance[0] = self.imu_yaw_var
        imu.orientation_covariance[4] = self.imu_yaw_var
        imu.orientation_covariance[8] = self.imu_yaw_var

        imu.angular_velocity.z = math.radians(gyro_dps)
        imu.angular_velocity_covariance[0] = self.imu_ang_var
        imu.angular_velocity_covariance[4] = self.imu_ang_var
        imu.angular_velocity_covariance[8] = self.imu_ang_var

        imu.linear_acceleration_covariance[0] = -1.0

        self.imu_pub.publish(imu)

    def publish_transform(self, stamp, q):
        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = self.odom_frame
        t.child_frame_id = self.base_frame
        t.transform.translation.x = self.x
        t.transform.translation.y = self.y
        t.transform.translation.z = 0.0
        t.transform.rotation = q
        self.tf_broadcaster.sendTransform(t)

    def publish_joint_states(self, stamp, rpm_l, rpm_r):
        js = JointState()
        js.header.stamp = stamp
        js.name = ['wheel_left_joint', 'wheel_right_joint']
        js.position = [self.wheel_pos_l, self.wheel_pos_r]
        js.velocity = [rpm_l * 2.0 * math.pi / 60.0,
                       rpm_r * 2.0 * math.pi / 60.0]
        self.joint_pub.publish(js)

    def report_flags(self, flags: int):
        if flags & FLAG_HALLDIR_L:
            self.get_logger().error('left wheel backwards')
        if flags & FLAG_HALLDIR_R:
            self.get_logger().error('right wheel backwards')
        if flags & FLAG_STALLCUT_L:
            self.get_logger().error(
                f'uhh left wheel stall... PWM {self.last_pwm[0]} was given '
                'but it didnt move')
        if flags & FLAG_STALLCUT_R:
            self.get_logger().error(
                f'uhh right wheel stall... PWM {self.last_pwm[1]} was given '
                'but it didnt move')
        if flags & (FLAG_OVERSPEED_L | FLAG_OVERSPEED_R):
            side = ' and '.join(n for f, n in ((FLAG_OVERSPEED_L, 'left'),
                                               (FLAG_OVERSPEED_R, 'right'))
                                if flags & f)
            self.get_logger().error(f'{side} runaway, wheels cut')
        if flags & FLAG_DEADMAN:
            self.get_logger().warn('firmware deadman tripped')
        if self.gyro_seen and not (flags & FLAG_GYRO_OK):
            self.get_logger().error('gyro dead. its dead gng')

    def handle_faults(self, flags: int):
        faulted = bool(flags & FAULT_MASK)

        if not faulted:
            self.fault_since = None
            return

        now = self.get_clock().now()
        if self.fault_since is None:
            self.fault_since = now
            names = []
            if flags & FLAG_HALLDIR_L:  names.append('hall_dir_left')
            if flags & FLAG_HALLDIR_R:  names.append('hall_dir_right')
            if flags & FLAG_STALLCUT_L: names.append('stall_left')
            if flags & FLAG_STALLCUT_R: names.append('stall_right')
            if flags & FLAG_OVERSPEED_L: names.append('overspeed_left')
            if flags & FLAG_OVERSPEED_R: names.append('overspeed_right')
            self.fault_pub.publish(String(data=','.join(names)))
            self.last_rpm = (0.0, 0.0)
            self.link.send('S')
            return

        if not self.auto_clear:
            return

        held = (now - self.fault_since).nanoseconds * 1e-9
        if held > 1.0:
            self.get_logger().warn('clearing base fault')
            self.link.send('V 0 0')
            self.fault_since = None

    def destroy_node(self):
        self.get_logger().info('motors off, bye')
        self.link.send('S')
        time.sleep(0.1)
        self.link.stop()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = MiraiBase()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
