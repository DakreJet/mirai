# mirai_gazebo

Simulated MIRAI in Gazebo. Same topics and frames as the real robot, so
slam_toolbox and Nav2 see the same interface in sim and on hardware.

```
mirai_gazebo/
  urdf/mirai_bot.urdf      Gazebo copy of the URDF (see "How the sim URDF differs")
  worlds/mirai_room.sdf    8 x 6 m test room with partitions and obstacles
  config/bridge.yaml       Gazebo <-> ROS topic map
  config/mirai.rviz        RViz view: robot, TF, scan, map
  launch/sim.launch.py     the one launch file
```

Built for **ROS 2 Jazzy + Gazebo Harmonic** (also fine on Kilted/Ionic and
Lyrical/Jetty). Humble/Fortress uses different plugin names and will not load it.


## 1. Install and build (once)

```bash
sudo apt install ros-jazzy-ros-gz ros-jazzy-slam-toolbox \
                 ros-jazzy-teleop-twist-keyboard ros-jazzy-nav2-map-server

cd ~/ros2_ws/src            # put the mirai_gazebo folder here
cd ~/ros2_ws
colcon build --packages-select mirai_gazebo
source install/setup.bash
```

After any edit to the URDF or world, run `colcon build` again: the launch file
reads the installed copy, not the one in `src/`.


## 2. Run

Terminal 1, simulation + RViz:
```bash
ros2 launch mirai_gazebo sim.launch.py
```

Terminal 2, drive it (keep this terminal focused while pressing keys):
```bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard
```
`i` forward, `,` back, `j`/`l` turn, `k` stop. Press `x` a few times first to
slow down; the default speed is quick for a room this size.

Launch options:

| option | default | |
|---|---|---|
| `slam:=true` | false | start slam_toolbox mapping |
| `rviz:=false` | true | skip RViz |
| `world:=/path/to.sdf` | mirai_room.sdf | use another world |
| `x:= y:= yaw:=` | 0 | spawn pose |


## 3. Make a map

```bash
ros2 launch mirai_gazebo sim.launch.py slam:=true
```
Drive slowly around the whole room, including into the alcove behind
partition A. Then save the map:
```bash
ros2 run nav2_map_server map_saver_cli -f ~/mirai_room_map
```


## 4. Quick health checks

```bash
ros2 topic hz /scan           # about 10 Hz
ros2 topic hz /odom           # about 30 Hz
ros2 topic echo /odom --once  # frame_id odom, child_frame_id base_footprint
ros2 run tf2_tools view_frames   # odom -> base_footprint -> base_link -> laser
```


## How the sim URDF differs from the real one

`urdf/mirai_bot.urdf` here is a **Gazebo copy**. The real robot keeps using
`mirai_description/urdf/mirai_bot.urdf`; don't replace that one with this.

1. **Body box lowered** (0.25 to 0.12 m tall, top at 0.15 m). The real Mirai's
   shell surrounds the LiDAR, which sees out through one opening, and
   `scan_mask` drops the shell returns. A solid box can't model that opening,
   so the sim body sits below the scan plane and the sim LiDAR sees a full 360°.
   The real robot sees about 200°, so scan matching is easier in sim than on
   hardware.
2. **Wheel inertia** put on the spin axis (Y). Only physics uses this.
3. **Gazebo section** added at the bottom: DiffDrive (stands in for Arduino +
   base_node), JointStatePublisher, a gpu_lidar on `laser`, and friction
   (frictionless caster, grippy wheels).

When you re-measure wheels, track or the LiDAR position, update **both** files.

The sim heading comes from the wheels only, like `robot.launch.py use_ekf:=false`.
The real robot fuses the gyro in the EKF, so it drifts much less on turns.


## Rules for sim vs real

- In sim, **do not** start `mirai_bringup` launch files, `base_node` or the
  sllidar driver. Gazebo replaces them.
- Don't run the sim and the real robot on the same network with the same
  `ROS_DOMAIN_ID`, or both will receive the same `/cmd_vel`.
- `/cmd_vel` is plain `Twist`. If your Nav2 is set to `TwistStamped`
  (default from Kilted onward), set `enable_stamped_cmd_vel: false`.


## If something is off

| symptom | likely cause |
|---|---|
| Robot doesn't move | sim paused (press play), or teleop terminal not focused |
| `/scan` silent or empty | weak GPU: change `ogre2` to `ogre` in mirai_room.sdf |
| Gazebo window black or crashes in a VM | run `export LIBGL_ALWAYS_SOFTWARE=1` before launching |
| RViz: "No map received" | normal unless `slam:=true` |
| Warning `gz_frame_id ... not defined in SDF. Copying` | harmless, it is how Gazebo is told the scan frame |

## Real Mirai map + Nav2

    ros2 launch mirai_gazebo sim_nav.launch.py            # spawn at map (0,0)
    ros2 launch mirai_gazebo sim_nav.launch.py x:=3 y:=1  # spawn elsewhere

`worlds/mirai_map.sdf` + `mirai_map_walls.stl` are generated from
`mirai_bringup/maps/mirai_map.yaml` (Gazebo world frame == map frame).
Walls = occupied cells + unexplored edges, so the robot can't leave the map.
AMCL starts at the spawn pose; just send "Nav2 Goal" in RViz.
Uses the real `nav2_params.yaml` (only use_sim_time / AMCL initial pose change).

After re-mapping, regenerate and rebuild:

    cd ~/mirai_ws/src/mirai_gazebo
    python3 scripts/map_to_world.py ../mirai_bringup/maps/mirai_map.yaml worlds/mirai_map.sdf
    cd ~/mirai_ws && colcon build --packages-select mirai_gazebo
