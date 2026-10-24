#!/usr/bin/env python3
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, OpaqueFunction,
                            TimerAction)
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _as_bool(text: str) -> bool:
    return str(text).strip().lower() in ('1', 'true', 'yes', 'on')


def launch_setup(context, *args, **kwargs):
    desc_share = get_package_share_directory('mirai_description')
    bringup_share = get_package_share_directory('mirai_bringup')

    urdf_path = os.path.join(desc_share, 'urdf', 'mirai_bot.urdf')
    with open(urdf_path, 'r') as f:
        robot_description = f.read()

    use_sim_time = _as_bool(LaunchConfiguration('use_sim_time').perform(context))
    use_ekf = _as_bool(LaunchConfiguration('use_ekf').perform(context))
    lidar_port = LaunchConfiguration('lidar_port').perform(context)
    base_port = LaunchConfiguration('base_port').perform(context)

    rsp = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[{
            'robot_description': robot_description,
            'use_sim_time': use_sim_time,
        }],
    )

    base = Node(
        package='mirai_base',
        executable='base_node',
        name='mirai_base',
        output='screen',
        respawn=True,
        respawn_delay=3.0,
        parameters=[
            os.path.join(bringup_share, 'config', 'base_params.yaml'),
            {'use_sim_time': use_sim_time,
             'port': base_port,
             'publish_tf': not use_ekf},
        ],
    )

    ekf = Node(
        package='robot_localization',
        executable='ekf_node',
        name='ekf_filter_node',
        output='screen',
        parameters=[
            os.path.join(bringup_share, 'config', 'ekf.yaml'),
            {'use_sim_time': use_sim_time},
        ],
    )

    lidar = Node(
        package='sllidar_ros2',
        executable='sllidar_node',
        name='sllidar',
        output='screen',
        respawn=True,
        respawn_delay=3.0,
        parameters=[{
            'channel_type': 'serial',
            'serial_port': lidar_port,
            'serial_baudrate': 115200,
            'frame_id': 'laser',
            'inverted': False,
            'angle_compensate': True,
            'scan_mode': 'Sensitivity',
        }],
        remappings=[('scan', 'scan_raw')],
    )

    mask = Node(
        package='mirai_base',
        executable='scan_mask',
        name='scan_mask',
        output='screen',
        respawn=True,
        respawn_delay=3.0,
        parameters=[{
            'min_valid_range': 0.27,
            'near_arcs_deg': [-135.0, -105.0, 105.0, 125.0],
            'near_arc_min_range': 0.32,
            'enable_angle_mask': False,
            'angle_min': -3.14159,
            'angle_max': 3.14159,
            'input_topic': 'scan_raw',
            'output_topic': 'scan',
            'report_period': 5.0,
            'use_sim_time': use_sim_time,
        }],
    )

    actions = [rsp, base]
    if use_ekf:
        actions.append(ekf)
    actions.append(TimerAction(period=3.0, actions=[lidar]))
    actions.append(TimerAction(period=6.0, actions=[mask]))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument(
            'use_ekf', default_value='true',
            description='Fuse wheel odometry with the gyro via '
                        'robot_localization, and let it own '
                        'odom -> base_footprint. false falls back to raw '
                        'wheel odometry from mirai_base, which is worth '
                        'doing once to see the difference the gyro makes.'),
        DeclareLaunchArgument(
            'base_port',
            default_value='/dev/serial/by-id/usb-1a86_USB2.0-Serial-if00-port0',
            description='Arduino. Use a by-id path or a udev symlink, never '
                        'ttyUSB0 -- those are assigned in plug order and will '
                        'swap with the LiDAR. See NOTES.txt item 4.'),
        DeclareLaunchArgument(
            'lidar_port',
            default_value='/dev/serial/by-id/usb-Silicon_Labs_CP2102_USB_to_UART_Bridge_Controller_0001-if00-port0',
            description='RPLidar A1. Same reasoning as base_port.'),

        OpaqueFunction(function=launch_setup),
    ])
