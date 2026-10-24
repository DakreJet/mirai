import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg = get_package_share_directory('mirai_gazebo')
    urdf_file = os.path.join(pkg, 'urdf', 'mirai_bot.urdf')
    bridge_file = os.path.join(pkg, 'config', 'bridge.yaml')
    rviz_file = os.path.join(pkg, 'config', 'mirai.rviz')
    default_world = os.path.join(pkg, 'worlds', 'mirai_room.sdf')

    with open(urdf_file, 'r') as f:
        robot_description = f.read()

    world = LaunchConfiguration('world')
    rviz = LaunchConfiguration('rviz')
    slam = LaunchConfiguration('slam')
    x = LaunchConfiguration('x')
    y = LaunchConfiguration('y')
    yaw = LaunchConfiguration('yaw')

    args = [
        DeclareLaunchArgument('world', default_value=default_world,
                              description='Full path to a Gazebo world .sdf'),
        DeclareLaunchArgument('rviz', default_value='true',
                              description='Open RViz'),
        DeclareLaunchArgument('slam', default_value='false',
                              description='Start slam_toolbox (online async mapping)'),
        DeclareLaunchArgument('x', default_value='0.0', description='Spawn x [m]'),
        DeclareLaunchArgument('y', default_value='0.0', description='Spawn y [m]'),
        DeclareLaunchArgument('yaw', default_value='0.0', description='Spawn heading [rad]'),
    ]

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution(
            [FindPackageShare('ros_gz_sim'), 'launch', 'gz_sim.launch.py'])),
        launch_arguments={
            'gz_args': ['-r -v 2 ', world],
            'on_exit_shutdown': 'true',
        }.items(),
    )

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[{'robot_description': robot_description,
                     'use_sim_time': True}],
    )

    spawn = Node(
        package='ros_gz_sim',
        executable='create',
        output='screen',
        arguments=['-topic', 'robot_description',
                   '-name', 'mirai_bot',
                   '-x', x, '-y', y, '-z', '0.01', '-Y', yaw],
    )

    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        output='screen',
        parameters=[{'config_file': bridge_file}],
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', rviz_file],
        parameters=[{'use_sim_time': True}],
        condition=IfCondition(rviz),
        output='log',
    )

    slam_node = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution(
            [FindPackageShare('slam_toolbox'), 'launch', 'online_async_launch.py'])),
        launch_arguments={'use_sim_time': 'true'}.items(),
        condition=IfCondition(slam),
    )

    return LaunchDescription(args + [
        gazebo,
        robot_state_publisher,
        spawn,
        bridge,
        rviz_node,
        slam_node,
    ])
