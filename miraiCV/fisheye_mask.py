import os
import sys

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SCALE = 0.5
CAM1_MATRIX = np.array([[800.0911603 * SCALE, 0.0, 783.85884608 * SCALE],
                        [0.0, 799.43781479 * SCALE, 660.35632 * SCALE],
                        [0.0, 0.0, 1.0]])
CAM1_DIST = np.array([[-3.23443280e-01, 1.13436887e-01, -1.02341389e-04, -3.35742602e-05, -1.90094697e-02]])
W, H = 820, 616
MARGIN = 8
RUN = 6

raw = cv2.imread(sys.argv[1])
raw = cv2.resize(raw, (W, H))
gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype(np.float32)
mean = cv2.blur(gray, (9, 9))
sq = cv2.blur(gray * gray, (9, 9))
texture = np.sqrt(np.maximum(sq - mean * mean, 0))
edges = cv2.Canny(cv2.GaussianBlur(raw, (3, 3), 0), 40, 110) > 0
ring = ~edges

cx, cy = W / 2, H / 2
angles = np.radians(np.arange(0, 360, 2.0))
pts = []
for a in angles:
    run = 0
    for r in range(int(np.hypot(W, H) / 2), 30, -1):
        x, y = int(round(cx + r * np.cos(a))), int(round(cy + r * np.sin(a)))
        if not (0 <= x < W and 0 <= y < H):
            continue
        if not ring[y, x]:
            pts.append((x, y))
            break
pts = np.array(pts, np.float32)
keep = np.ones(len(pts), bool)
for _ in range(6):
    (ex, ey), (ea, eb), eang = cv2.fitEllipse(pts[keep])
    t = np.radians(eang)
    dx, dy = pts[:, 0] - ex, pts[:, 1] - ey
    u = (dx * np.cos(t) + dy * np.sin(t)) / (ea / 2)
    v = (-dx * np.sin(t) + dy * np.cos(t)) / (eb / 2)
    res = np.abs(np.hypot(u, v) - 1)
    keep = res <= np.quantile(res, 0.7)
valid_raw = np.zeros((H, W), np.uint8)
cv2.ellipse(valid_raw, ((ex, ey), (ea - 2 * MARGIN, eb - 2 * MARGIN), eang), 255, -1)
BOTTOM_CUT = int(sys.argv[3]) if len(sys.argv) > 3 else 480
valid_raw[BOTTOM_CUT:, :] = 0
poly = cv2.ellipse2Poly((int(ex), int(ey)), (int(ea / 2 - MARGIN), int(eb / 2 - MARGIN)), int(eang), 0, 360, 5)
radii = np.array([ea / 2, eb / 2])
cx, cy = ex, ey

new_matrix, _ = cv2.getOptimalNewCameraMatrix(CAM1_MATRIX, CAM1_DIST, (W, H), 0, (W, H))
map1, map2 = cv2.initUndistortRectifyMap(CAM1_MATRIX, CAM1_DIST, None, new_matrix, (W, H), cv2.CV_16SC2)
valid = cv2.remap(valid_raw, map1, map2, cv2.INTER_NEAREST, borderValue=0)
und = cv2.remap(raw, map1, map2, cv2.INTER_LINEAR)
cv2.imwrite(os.path.join(BASE_DIR, 'fisheye_mask.png'), valid)

prev_raw = raw.copy()
raw_contours, _ = cv2.findContours(valid_raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cv2.drawContours(prev_raw, raw_contours, -1, (0, 255, 0), 2)
prev_und = und.copy()
prev_und[valid == 0] = (prev_und[valid == 0] * 0.35 + np.array([0, 0, 120])).astype(np.uint8)
contours, _ = cv2.findContours(valid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cv2.drawContours(prev_und, contours, -1, (0, 255, 0), 2)
out = np.concatenate([prev_raw, np.full((H, 10, 3), 60, np.uint8), prev_und], 1)
cv2.imwrite(sys.argv[2] if len(sys.argv) > 2 else os.path.join(BASE_DIR, 'fisheye_mask_preview.png'), out)
cols = np.where(valid[H - 1] > 0)[0]
bottom = [int(np.max(np.where(valid[:, c] > 0)[0])) if (valid[:, c] > 0).any() else -1 for c in (W // 4, W // 2, 3 * W // 4)]
print(f'centre ({cx:.0f},{cy:.0f}) radius min {radii.min():.0f} max {radii.max():.0f} px | usable {100 * (valid > 0).mean():.0f}% of the straightened picture')
print(f'lowest usable row at left/middle/right: {bottom} (picture height {H})')
