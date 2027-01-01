#!/usr/bin/env python3
import argparse
import os
import struct

import numpy as np
import yaml
from PIL import Image


def load_map(yaml_path):
    with open(yaml_path) as f:
        meta = yaml.safe_load(f)
    img_path = os.path.join(os.path.dirname(yaml_path), meta['image'])
    img = np.array(Image.open(img_path).convert('L')).astype(float) / 255.0
    if not meta.get('negate', 0):
        img = 1.0 - img
    occ = img > meta['occupied_thresh']
    free = img < meta['free_thresh']
    return meta, occ, free


def dilate(mask, r):
    out = mask.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out |= np.roll(np.roll(mask, dy, 0), dx, 1)
    return out


def rectangles(mask):
    mask = mask.copy()
    h, w = mask.shape
    rects = []
    for y in range(h):
        x = 0
        while x < w:
            if not mask[y, x]:
                x += 1
                continue
            x1 = x
            while x1 < w and mask[y, x1]:
                x1 += 1
            y1 = y + 1
            while y1 < h and mask[y1, x:x1].all():
                y1 += 1
            mask[y:y1, x:x1] = False
            rects.append((x, y, x1, y1))
            x = x1
    return rects


def main():
    p = argparse.ArgumentParser()
    p.add_argument('map_yaml')
    p.add_argument('out_sdf')
    p.add_argument('--height', type=float, default=1.0, help='wall height [m]')
    p.add_argument('--no-close', action='store_true',
                   help='only use occupied cells; leave unexplored edges open')
    a = p.parse_args()

    meta, occ, free = load_map(a.map_yaml)
    res = meta['resolution']
    ox, oy = meta['origin'][0], meta['origin'][1]
    h = occ.shape[0]

    walls = occ.copy()
    if not a.no_close:
        unknown = ~occ & ~free
        walls |= unknown & dilate(free, 1)
    neighbours = sum(np.roll(np.roll(walls, dy, 0), dx, 1)
                     for dy in (-1, 0, 1) for dx in (-1, 0, 1)) - walls
    walls &= neighbours > 0

    rects = rectangles(walls)

    tris = []
    z1 = a.height
    for (x0, y0, x1, y1) in rects:
        X0, X1 = ox + x0 * res, ox + x1 * res
        Y0, Y1 = oy + (h - y1) * res, oy + (h - y0) * res
        v = [(X0, Y0, 0), (X1, Y0, 0), (X1, Y1, 0), (X0, Y1, 0),
             (X0, Y0, z1), (X1, Y0, z1), (X1, Y1, z1), (X0, Y1, z1)]
        for f in ((0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
                  (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)):
            tris.append([v[i] for i in f])
    stl_name = os.path.splitext(os.path.basename(a.out_sdf))[0] + '_walls.stl'
    stl_path = os.path.join(os.path.dirname(os.path.abspath(a.out_sdf)), stl_name)
    with open(stl_path, 'wb') as f:
        f.write(b'mirai map walls'.ljust(80, b' '))
        f.write(struct.pack('<I', len(tris)))
        for t in tris:
            f.write(struct.pack('<3f', 0, 0, 0))
            for p in t:
                f.write(struct.pack('<3f', *p))
            f.write(b'\0\0')
    mesh = f'<geometry><mesh><uri>{stl_name}</uri></mesh></geometry>'

    world = f'''<?xml version="1.0"?>
<sdf version="1.9">
  <world name="mirai_map">

    <physics name="1ms" type="ignored">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>

    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>

    <light type="directional" name="sun">
      <cast_shadows>false</cast_shadows>
      <pose>0 0 10 0 0 0</pose>
      <diffuse>0.8 0.8 0.8 1</diffuse>
      <specular>0.2 0.2 0.2 1</specular>
      <direction>-0.5 0.1 -0.9</direction>
    </light>

    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <collision name="collision">
          <geometry><plane><normal>0 0 1</normal><size>100 100</size></plane></geometry>
        </collision>
        <visual name="visual">
          <geometry><plane><normal>0 0 1</normal><size>100 100</size></plane></geometry>
          <material><ambient>0.85 0.85 0.85 1</ambient><diffuse>0.85 0.85 0.85 1</diffuse></material>
        </visual>
      </link>
    </model>

    <model name="mirai_map_walls">
      <static>true</static>
      <link name="walls">
        <collision name="collision">{mesh}</collision>
        <visual name="visual">{mesh}
          <material><ambient>0.55 0.55 0.6 1</ambient><diffuse>0.55 0.55 0.6 1</diffuse></material>
        </visual>
      </link>
    </model>

  </world>
</sdf>
'''
    with open(a.out_sdf, 'w') as f:
        f.write(world)
    print(f'wrote {a.out_sdf}')


if __name__ == '__main__':
    main()
