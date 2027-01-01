# Mirai — campus robot base

ROS 2 Jazzy workspace for Mirai, the hoverboard-motor robot that carries the
[MIRAI](https://github.com/Skyresist/MIRAI) voice assistant around BINUS ASO.
It runs on a Raspberry Pi: it maps the building with slam_toolbox, localizes
with AMCL, drives with Nav2, and takes "bring me to the cafe" requests from the
Jetson that runs the MIRAI voice assistant.

```
 Jetson (MIRAI LLM) ──UART──► nav_bridge ──► Nav2 ──► /cmd_vel
                                                            │
 RPLIDAR ─► sllidar_ros2 ─► scan_mask ─► /scan              ▼
                                                        base_node ◄─USB serial─► Arduino Uno
 MPU6050 gyro + hall sensors ─────────────────────────► (firmware/)  ─► hoverboard controllers
```

## Hardware

| Part | Detail |
|---|---|
| Drive | 2 hoverboard hub motors, 165 mm wheels, 435 mm track, 90 hall counts/rev |
| Controller | Arduino Uno (`firmware/`), closed-loop RPM, stall/overspeed/deadman faults |
| IMU | MPU6050 gyro on the Uno, mounted flat, fused by robot_localization EKF |
| Lidar | Slamtec RPLIDAR, `Sensitivity` mode, 115200 baud |
| Computer | Raspberry Pi, aarch64 Ubuntu 24.04, hostname `miraimirai` |
| Voice | NVIDIA Jetson running [MIRAI](https://github.com/Skyresist/MIRAI) |

## Repository layout

```
src/
  mirai_base/         base_node (serial bridge, odom, IMU), scan_mask, goto, patrol,
                      explore, nav_bridge, costmap_reset, pose_logger
  mirai_bringup/      launch files, Nav2 / EKF / slam_toolbox params, behavior trees,
                      maps (mirai_map + keepout no-go mask), standby points, places
  mirai_description/  URDF and RViz config
  mirai_gazebo/       Gazebo Harmonic sim on the real map (see its README)
  sllidar_ros2/       Slamtec lidar driver (git submodule, upstream, unmodified)
firmware/             PlatformIO project for the Arduino Uno
```

## Get the code

```bash
git clone --recurse-submodules git@github.com:DakreJet/mirai.git ~/mirai_ws
```

Already cloned without the submodule: `git submodule update --init`.

## Build

```bash
cd ~/mirai_ws
rosdep install --from-paths src --ignore-src -y
colcon build
source install/setup.bash
```

Firmware (on a machine with PlatformIO):

```bash
cd firmware && pio run
```

## Run

| Command | What it does |
|---|---|
| `ros2 launch mirai_bringup robot.launch.py` | base + lidar + EKF only |
| `ros2 launch mirai_bringup mapping.launch.py` | make a new map |
| `ros2 launch mirai_bringup navigation.launch.py` | AMCL + Nav2 on `mirai_map` |
| `ros2 launch mirai_bringup slam_nav.launch.py` | map and navigate together |
| `ros2 launch mirai_bringup explore.launch.py` | frontier auto-mapping |
| `ros2 run mirai_base goto <point>` | drive to a standby point (A–G, home) |
| `ros2 run mirai_base patrol` | loop through the standby points |
| `ros2 run mirai_base nav_bridge` | serial command link to the Jetson (`/dev/serial0`) |
| `ros2 launch mirai_gazebo sim_nav.launch.py` | full Nav2 stack in Gazebo (laptop) |

On the robot, navigation normally runs as the `mirai-nav` systemd user service
and starts at boot.

### Pi ⇄ Jetson link (nav_bridge)

The Jetson sends one text line per command over a 3.3 V UART, 115200 baud;
the Pi answers each with one line, `<code> <json>`.

| Jetson sends | Pi answers (example) |
|---|---|
| `GOTO cafe` | `200 {"ok": true, "action": "goto", "place": "cafe"}` |
| `HOME` | `200 {"ok": true, "action": "home", "place": "home"}` |
| `PATROL` | `200 {"ok": true, "action": "patrol"}` |
| `STOP` | `200 {"ok": true, "action": "stop", "canceled": true}` |
| `STATUS` | `200 {"nav": true, "mode": "goto", "target": "cafe", "result": null}` |
| `PLACES` | `200 {"cafe": true, "marketing": false, ...}` |

Errors: `404 unknown_place` / `404 no_spot` (place has no coordinates yet),
`503 nav_down`, `502 goal_rejected`, `400 bad_command` / `400 no_place`.
Lines starting with `#` are ignored.

Wiring (Raspberry Pi 40-pin ⇄ Jetson 40-pin):

| Pi | Jetson |
|---|---|
| pin 8 (TXD) | pin 10 (RXD) |
| pin 10 (RXD) | pin 8 (TXD) |
| pin 6 (GND) | pin 6 (GND) |

Pi port: `link_port` parameter, default `/dev/serial0`. Jetson port:
`MIRAI_NAV_PORT` in MIRAI, default `/dev/ttyTHS1`. The serial console must be
off on the Pi's UART, and both users need the `dialout` group.

Try the link by hand from the Jetson:

```bash
python3 -m serial.tools.miniterm /dev/ttyTHS1 115200
```

For checks on the Pi itself, nav_bridge also answers HTTP on `127.0.0.1:8765`
(not reachable over WiFi):

```bash
curl -s localhost:8765/status
curl -s -X POST localhost:8765/goto -d '{"place":"cafe"}'
curl -s -X POST localhost:8765/stop
```

Places are defined in `mirai_bringup/config/places.yaml` and point at
standby points in `standby_points.yaml`. An empty `{}` means that place has no
spot yet.

## Serial protocol (Uno ⇄ base_node, 115200 baud)

| Line | Meaning |
|---|---|
| `V <l_rpm> <r_rpm>` | closed-loop wheel speed |
| `P <l_pwm> <r_pwm>` | open-loop PWM |
| `S` | stop |
| `Z` | zero ticks, clear faults |
| `D <ms>` | deadman timeout |
| `E` | diagnostics |
| `T <ticks_l> <ticks_r> <rpm_l> <rpm_r> <pwm_l> <pwm_r> <flags> <gyro_dps> <heading_deg>` | telemetry from the Uno |
| `# <text>` | log text from the Uno |

Flags: 1/2 L/R stalled, 4 braking, 8 deadman, 16/32 L/R hall-direction fault,
64/128 L/R stall fault, 256 gyro ok, 512/1024 L/R overspeed fault.

## Tuning at a glance

- Nav2 speed 0.35 m/s, rotation 0.67 rad/s (base_node limits 0.8 m/s, 1.0 rad/s)
- Regulated Pure Pursuit controller, NavFn planner, keepout filter for no-go zones
- Map: 0.05 m/cell

## Other folders

- `miraiCV/`: camera Pi code (people, faces, lanyard). `lanyard.pt` is the trained lanyard model. Packages are in `requirements.txt`; `yolo26n.pt` is the stock Ultralytics model and is not included. Training images: [ID-Cards Segmentation](https://universe.roboflow.com/id-card-detection/id-cards-segmentation/dataset/1) (CC BY 4.0).

## Maps and places are not included

The floor maps, room coordinates and start pose are private, so they were removed.
To run navigation in your own building:

1. Make a map with `mapping.launch.py` and save it as `src/mirai_bringup/maps/mirai_map.pgm` and `.yaml`.
2. Draw a no-go mask the same size and save it as `mirai_keepout.pgm` and `.yaml` in the same folder.
3. Fill in `standby_points.yaml`, `places.yaml` and `initial_pose` in `nav2_params.yaml`.
4. For the simulator, build the walls with `src/mirai_gazebo/scripts/map_to_world.py`.

## License

MIT, see [LICENSE](LICENSE). `src/sllidar_ros2` keeps Slamtec's own license.
