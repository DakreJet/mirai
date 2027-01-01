import os
import tempfile

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription,
                            OpaqueFunction, TimerAction)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def sim_params(context):
    src = LaunchConfiguration('params_file').perform(context)
    with open(src) as f:
        params = yaml.safe_load(f)
    for node in params.values():
        if isinstance(node, dict) and 'ros__parameters' in node:
            node['ros__parameters']['use_sim_time'] = True
    amcl = params['amcl']['ros__parameters']
    amcl['set_initial_pose'] = True
    amcl['initial_pose'] = {
        'x': float(LaunchConfiguration('x').perform(context)),
        'y': float(LaunchConfiguration('y').perform(context)),
        'z': 0.0,
        'yaw': float(LaunchConfiguration('yaw').perform(context)),
    }
    bt_dir = os.path.join(get_package_share_directory('mirai_bringup'), 'behavior_trees')
    bt = params.setdefault('bt_navigator', {}).setdefault('ros__parameters', {})
    bt['default_nav_to_pose_bt_xml'] = os.path.join(
        bt_dir, 'mirai_navigate_to_pose_w_replanning_and_recovery.xml')
    bt['default_nav_through_poses_bt_xml'] = os.path.join(
        bt_dir, 'mirai_navigate_through_poses_w_replanning_and_recovery.xml')
    out =tempfile.NamedTemporaryFile('w', prefix='mirai_sim_nav2_',
                                      suffix='.yaml', delete=False)
    yaml.safe_dump(params, out)
    out.close()

    nav2 = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('nav2_bringup'), 'launch', 'bringup_launch.py')),
        launch_arguments={
            'map': LaunchConfiguration('map'),
            'use_sim_time': 'true',
            'params_file': out.name,
            'autostart': 'true',
            'slam': 'False',
        }.items(),
    )
    return [nav2]


def generate_launch_description():
    pkg = get_package_share_directory('mirai_gazebo')
    bringup = get_package_share_directory('mirai_bringup')
    nav2_share = get_package_share_directory('nav2_bringup')

    sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(pkg, 'launch', 'sim.launch.py')),
        launch_arguments={
            'world': os.path.join(pkg, 'worlds', 'mirai_map.sdf'),
            'rviz': 'false',
            'x': LaunchConfiguration('x'),
            'y': LaunchConfiguration('y'),
            'yaw': LaunchConfiguration('yaw'),
        }.items(),
    )

    rviz = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', os.path.join(nav2_share, 'rviz', 'nav2_default_view.rviz')],
        parameters=[{'use_sim_time': True}],
        output='log',
    )

    return LaunchDescription([
        DeclareLaunchArgument('x', default_value='0.0', description='Spawn x in map frame [m]'),
        DeclareLaunchArgument('y', default_value='0.0', description='Spawn y in map frame [m]'),
        DeclareLaunchArgument('yaw', default_value='0.0', description='Spawn heading [rad]'),
        DeclareLaunchArgument(
            'map', default_value=os.path.join(bringup, 'maps', 'mirai_map.yaml')),
        DeclareLaunchArgument(
            'params_file', default_value=os.path.join(bringup, 'config', 'nav2_params.yaml')),
        DeclareLaunchArgument(
            'keepout_mask', default_value=os.path.join(bringup, 'maps', 'mirai_keepout.yaml')),
        sim,
        rviz,
        Node(package='nav2_map_server', executable='map_server',
             name='filter_mask_server', output='screen',
             parameters=[{'use_sim_time': True,
                          'yaml_filename': LaunchConfiguration('keepout_mask'),
                          'topic_name': '/keepout_filter_mask',
                          'frame_id': 'map'}]),
        Node(package='nav2_map_server', executable='costmap_filter_info_server',
             name='costmap_filter_info_server', output='screen',
             parameters=[{'use_sim_time': True,
                          'type': 0,
                          'filter_info_topic': '/costmap_filter_info',
                          'mask_topic': '/keepout_filter_mask',
                          'base': 0.0,
                          'multiplier': 1.0}]),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
             name='lifecycle_manager_costmap_filters', output='screen',
             parameters=[{'use_sim_time': True,
                          'autostart': True,
                          'node_names': ['filter_mask_server',
                                         'costmap_filter_info_server']}]),
        TimerAction(period=8.0, actions=[OpaqueFunction(function=sim_params)]),
    ])
