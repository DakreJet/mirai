from setuptools import setup

package_name = 'mirai_base'

setup(
    name=package_name,
    version='1.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Mirai',
    maintainer_email='you@example.com',
    description='Serial bridge, wheel odometry, scan masking and frontier exploration for Mirai.',
    license='MIT',
    entry_points={
        'console_scripts': [
            'base_node = mirai_base.base_node:main',
            'scan_mask = mirai_base.scan_mask:main',
            'explore = mirai_base.explore:main',
            'pose_logger = mirai_base.pose_logger:main',
            'costmap_reset = mirai_base.costmap_reset:main',
            'goto = mirai_base.goto:main',
            'patrol = mirai_base.patrol:main',
            'nav_bridge = mirai_base.nav_bridge:main',
            'visitor_finder = mirai_base.visitor_finder:main',
        ],
    },
)
