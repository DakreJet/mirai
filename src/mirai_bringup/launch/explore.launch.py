#!/usr/bin/env python3
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent,
                            IncludeLaunchDescription, LogInfo,
                            RegisterEventHandler, TimerAction)
from launch.events import matches_action
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import LifecycleNode, Node
from launch_ros.event_handlers import OnStateTransition
from launch_ros.events.lifecycle import ChangeState
from lifecycle_msgs.msg import Transition


def generate_launch_description():
    bringup_share = get_package_share_directory('mirai_bringup')
    nav2_share = get_package_share_directory('nav2_bringup')
    use_sim_time = LaunchConfiguration('use_sim_time')

    robot = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(bringup_share, 'launch', 'robot.launch.py')),
    )

    slam = LifecycleNode(
        package='slam_toolbox',
        executable='async_slam_toolbox_node',
        name='slam_toolbox',
        namespace='',
        output='screen',
        parameters=[
            os.path.join(bringup_share, 'config', 'slam_toolbox.yaml'),
            {'use_sim_time': use_sim_time},
        ],
    )

    configure = EmitEvent(event=ChangeState(
        lifecycle_node_matcher=matches_action(slam),
        transition_id=Transition.TRANSITION_CONFIGURE))

    activate_once_inactive = RegisterEventHandler(OnStateTransition(
        target_lifecycle_node=slam,
        start_state='configuring',
        goal_state='inactive',
        entities=[
            LogInfo(msg='slam activating'),
            EmitEvent(event=ChangeState(
                lifecycle_node_matcher=matches_action(slam),
                transition_id=Transition.TRANSITION_ACTIVATE)),
        ],
    ))

    nav2 = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(nav2_share, 'launch', 'navigation_launch.py')),
        launch_arguments={
            'use_sim_time': use_sim_time,
            'params_file': LaunchConfiguration('params_file'),
            'autostart': 'true',
        }.items(),
    )

    explorer = Node(
        package='mirai_base',
        executable='explore',
        name='explore',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time,

            'min_frontier_cells': 10,

            'distance_weight': 0.35,
            'size_weight': 2.0,
            'turn_weight': 1.2,
            'min_goal_distance': 0.90,

            'spin_at_goal': False,
            'spin_angle': 3.14,

            'goal_timeout': 90.0,
            'plan_period': 3.0,
            'settle_time': 2.0,
            'robot_frame': 'base_footprint',
        }],
    )

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument(
            'params_file',
            default_value=os.path.join(bringup_share, 'config', 'nav2_params.yaml')),

        robot,
        activate_once_inactive,

        TimerAction(period=9.0, actions=[slam]),
        TimerAction(period=12.0, actions=[
            LogInfo(msg='slam configuring'), configure]),
        TimerAction(period=16.0, actions=[nav2]),
        TimerAction(period=28.0, actions=[
            LogInfo(msg='exploring'), explorer]),
    ])
