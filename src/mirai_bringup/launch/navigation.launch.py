#!/usr/bin/env python3
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from nav2_common.launch import RewrittenYaml


def generate_launch_description():
    bringup_share = get_package_share_directory('mirai_bringup')
    nav2_share = get_package_share_directory('nav2_bringup')

    map_yaml = LaunchConfiguration('map')
    keepout_yaml = LaunchConfiguration('keepout_mask')
    params_file = LaunchConfiguration('params_file')
    use_sim_time = LaunchConfiguration('use_sim_time')
    autostart = LaunchConfiguration('autostart')

    robot = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(bringup_share, 'launch', 'robot.launch.py')),
    )

    bt_dir = os.path.join(bringup_share, 'behavior_trees')
    nav2_params = RewrittenYaml(
        source_file=params_file,
        param_rewrites={
            'default_nav_to_pose_bt_xml': os.path.join(
                bt_dir, 'mirai_navigate_to_pose_w_replanning_and_recovery.xml'),
            'default_nav_through_poses_bt_xml': os.path.join(
                bt_dir, 'mirai_navigate_through_poses_w_replanning_and_recovery.xml'),
        },
        convert_types=True)

    nav2 = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(nav2_share, 'launch', 'bringup_launch.py')),
        launch_arguments={
            'map': map_yaml,
            'use_sim_time': use_sim_time,
            'params_file': nav2_params,
            'autostart': autostart,
            'slam': 'False',
        }.items(),
    )

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('autostart', default_value='true'),
        DeclareLaunchArgument(
            'map', default_value=os.path.join(bringup_share, 'maps', 'mirai_map.yaml'),
            description='Saved map produced by mapping.launch.py + map_saver_cli'),
        DeclareLaunchArgument(
            'params_file',
            default_value=os.path.join(bringup_share, 'config', 'nav2_params.yaml')),

        DeclareLaunchArgument(
            'keepout_mask',
            default_value=os.path.join(bringup_share, 'maps', 'mirai_keepout.yaml'),
            description='No-go zones (black) for the planner, same grid as map'),

        robot,
        TimerAction(period=9.0, actions=[nav2]),

        Node(package='nav2_map_server', executable='map_server',
             name='filter_mask_server', output='screen',
             parameters=[{'use_sim_time': use_sim_time,
                          'yaml_filename': keepout_yaml,
                          'topic_name': '/keepout_filter_mask',
                          'frame_id': 'map'}]),
        Node(package='nav2_map_server', executable='costmap_filter_info_server',
             name='costmap_filter_info_server', output='screen',
             parameters=[{'use_sim_time': use_sim_time,
                          'type': 0,
                          'filter_info_topic': '/costmap_filter_info',
                          'mask_topic': '/keepout_filter_mask',
                          'base': 0.0,
                          'multiplier': 1.0}]),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
             name='lifecycle_manager_costmap_filters', output='screen',
             parameters=[{'use_sim_time': use_sim_time,
                          'autostart': True,
                          'node_names': ['filter_mask_server',
                                         'costmap_filter_info_server']}]),
        Node(package='mirai_base', executable='costmap_reset',
             name='costmap_reset', output='screen'),
    ])
