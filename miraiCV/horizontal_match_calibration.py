"""
horizontal_match_calibration.py

Tool for calibrating MAX_HORIZ_MATCH_PX for face-to-body matching.

HOW TO USE:
  1. Run this script on the robot with both cameras active.
  2. Stand at a known distance (e.g. 1m, 2m, 3m, 4m, 5m).
  3. At each distance, stand at the LEFT edge of Camera 2's frame,
     then the RIGHT edge, then the CENTER.
  4. Press SPACE to log the current coordinates to the terminal + CSV.
  5. Press Q to quit.

The CSV will show you the horizontal offset between your body center
in Camera 1 (scaled to Cam2 space) and your face center in Camera 2.
The maximum offset you observe across all positions/distances is a
good upper bound for MAX_HORIZ_MATCH_PX.
"""

import cv2
import numpy as np
import math
import csv
import os
import time
from datetime import datetime
from picamera2 import Picamera2
from src.face_detector_updated_c import FaceDetector
from src.detector import HumanDetector
from src.tracker import MultiObjectTracker
from src.bev_visualizer import BEVVisualizer

# =============================================================================
# Camera settings — copied directly from main.py
# =============================================================================

SCALE = 0.5
CAM1_MATRIX = np.array([[800.0911603  * SCALE,  0.0,                  783.85884608 * SCALE],
                         [0.0,                  799.43781479 * SCALE,  660.35632    * SCALE],
                         [0.0,                  0.0,                   1.0          ]])
CAM1_DIST   = np.array([[-3.23443280e-01,  1.13436887e-01,
                          -1.02341389e-04, -3.35742602e-05, -1.90094697e-02]])
CAM1_W, CAM1_H = 820, 616

BEV_FX       = CAM1_MATRIX[0, 0]
BEV_FY       = CAM1_MATRIX[1, 1]
BEV_CX       = CAM1_MATRIX[0, 2]
BEV_CY       = CAM1_MATRIX[1, 2]
BEV_HEIGHT   = 0.7
BEV_TILT_DEG = 13

SCALE2 = 0.75
CAM2_MATRIX  = np.array([[1.26886184e+03 * SCALE2,  0.0,                   8.27774756e+02 * SCALE2],
                          [0.0,                   1.26825185e+03 * SCALE2,  6.26629805e+02 * SCALE2],
                          [0.0,                   0.0,                   1.0          ]])
CAM2_DIST    = np.array([[1.99214797e-01, -5.64464341e-01,
                           5.45786115e-04, 1.70060221e-04, 4.38540113e-01]])
CAM2_W, CAM2_H = 1230, 929

# Scale factor: converts Camera 1 pixel X to Camera 2 pixel X space
SCALE_X = CAM2_W / CAM1_W

# =============================================================================
# Output CSV
# =============================================================================
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
TIMESTAMP   = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
CSV_PATH    = os.path.join(BASE_DIR, f"horiz_calib_{TIMESTAMP}.csv")

# =============================================================================
# Main
# =============================================================================

def main():
    # --- Modules ---
    detector = HumanDetector()
    tracker  = MultiObjectTracker()
    bev      = BEVVisualizer(
        fx=BEV_FX, fy=BEV_FY, cx=BEV_CX, cy=BEV_CY,
        height=BEV_HEIGHT, tilt_deg=BEV_TILT_DEG
    )
    face_detector = FaceDetector()

    # --- Undistortion maps ---
    cam1_new_matrix, _ = cv2.getOptimalNewCameraMatrix(
        CAM1_MATRIX, CAM1_DIST, (CAM1_W, CAM1_H), 0, (CAM1_W, CAM1_H)
    )
    cam1_map1, cam1_map2 = cv2.initUndistortRectifyMap(
        CAM1_MATRIX, CAM1_DIST, None, cam1_new_matrix, (CAM1_W, CAM1_H), cv2.CV_16SC2
    )

    cam2_new_matrix, _ = cv2.getOptimalNewCameraMatrix(
        CAM2_MATRIX, CAM2_DIST, (CAM2_W, CAM2_H), 0, (CAM2_W, CAM2_H)
    )
    cam2_map1, cam2_map2 = cv2.initUndistortRectifyMap(
        CAM2_MATRIX, CAM2_DIST, None, cam2_new_matrix, (CAM2_W, CAM2_H), cv2.CV_16SC2
    )

    # --- Cameras ---
    picam1 = Picamera2(0)
    picam1.configure(picam1.create_preview_configuration(
        main={"format": "BGR888", "size": (CAM1_W, CAM1_H)}
    ))
    picam1.start()

    picam2 = Picamera2(1)
    picam2.configure(picam2.create_preview_configuration(
        main={"format": "BGR888", "size": (CAM2_W, CAM2_H)}
    ))
    picam2.start()

    # --- CSV ---
    csv_file = open(CSV_PATH, "w", newline="")
    writer   = csv.writer(csv_file)
    writer.writerow([
        "sample", "distance_note",
        "body_cx_cam1", "body_cx_cam2_scaled",
        "face_cx_cam2",
        "horiz_offset_px",
        "bev_X", "bev_Z"
    ])
    sample_count = 0

    print("\n=== Horizontal Match Calibration ===")
    print(f"Camera 2 half-FOV: {math.degrees(math.atan2(CAM2_W/2, CAM2_MATRIX[0,0])):.1f}°")
    print(f"Scale X (Cam1 → Cam2): {SCALE_X:.3f}")
    print(f"Output CSV: {CSV_PATH}")
    print("\nControls:")
    print("  SPACE — log current frame")
    print("  Q     — quit\n")

    frame_count = 0
    prev_time   = 0

    while True:
        frame_count += 1

        frame1 = picam1.capture_array()
        frame1 = cv2.cvtColor(frame1, cv2.COLOR_RGB2BGR)
        frame1 = cv2.remap(frame1, cam1_map1, cam1_map2, cv2.INTER_LINEAR)

        frame2 = picam2.capture_array()
        frame2 = cv2.cvtColor(frame2, cv2.COLOR_RGB2BGR)
        frame2 = cv2.remap(frame2, cam2_map1, cam2_map2, cv2.INTER_LINEAR)

        current_time = time.time()
        fps = 1 / (current_time - prev_time) if prev_time != 0 else 0
        prev_time = current_time

        # --- Camera 1: detect + track ---
        detections, _, _ = detector.detect(frame1)
        tracks = tracker.update(detections.copy())

        frame1_disp = frame1.copy()
        frame2_disp = frame2.copy()

        # --- Camera 1: draw body bboxes + scaled center ---
        body_info = []   # list of (track_id, body_cx_cam1, body_cx_cam2_scaled, bev_X, bev_Z)
        for track in tracks:
            x1, y1, x2, y2 = map(int, track.bbox)
            body_cx_cam1       = (x1 + x2) / 2
            body_cx_cam2_scaled = body_cx_cam1 * SCALE_X

            u      = int(body_cx_cam1)
            v      = y2
            result = bev.pixel_to_ground(u, v)
            bev_X, bev_Z = result if result else (None, None)

            dist_str = f"X={bev_X:+.2f} Z={bev_Z:.2f}" if result else "out of range"

            cv2.rectangle(frame1_disp, (x1, y1), (x2, y2), (0, 200, 255), 2)
            cv2.circle(frame1_disp, (int(body_cx_cam1), (y1+y2)//2), 5, (0, 200, 255), -1)
            cv2.putText(frame1_disp, f"ID{track.id} cx={int(body_cx_cam1)}",
                        (x1, y1 - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
            cv2.putText(frame1_disp, dist_str,
                        (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

            body_info.append((track.id, body_cx_cam1, body_cx_cam2_scaled, bev_X, bev_Z))

        # --- Camera 2: detect faces ---
        face_info = []   # list of (face_cx, face_bbox)
        for face_visible, face_bbox in face_detector.detect_all(frame2):
            if not face_visible:
                continue
            fx1, fy1, fx2, fy2 = face_bbox
            face_cx = (fx1 + fx2) / 2
            face_info.append((face_cx, face_bbox))

            cv2.rectangle(frame2_disp, (fx1, fy1), (fx2, fy2), (0, 255, 0), 2)
            cv2.circle(frame2_disp, (int(face_cx), (fy1+fy2)//2), 5, (0, 255, 0), -1)
            cv2.putText(frame2_disp, f"cx={int(face_cx)}",
                        (fx1, fy1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # --- Compute and display offsets live ---
        offset_lines = []
        if body_info and face_info:
            for (tid, body_cx_cam1, body_cx_cam2_scaled, bev_X, bev_Z) in body_info:
                # Closest face
                best_face_cx = min(face_info, key=lambda f: abs(f[0] - body_cx_cam2_scaled))[0]
                offset = abs(best_face_cx - body_cx_cam2_scaled)
                offset_lines.append(
                    f"  ID{tid}: body_cx_cam2={int(body_cx_cam2_scaled)}  "
                    f"face_cx={int(best_face_cx)}  offset={int(offset)}px"
                )

        # --- HUD ---
        cv2.putText(frame1_disp, f"FPS: {int(fps)}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(frame1_disp, "SPACE=log  Q=quit",
                    (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        cv2.imshow("Cam1 - Body (wide FOV)", frame1_disp)
        cv2.imshow("Cam2 - Face (narrow FOV)", frame2_disp)

        # --- Terminal live readout ---
        if frame_count % 15 == 0:
            print(f"\r[Frame {frame_count}] "
                  f"Bodies: {len(body_info)}  Faces: {len(face_info)}  "
                  + (offset_lines[0] if offset_lines else ""), end="", flush=True)

        key = cv2.waitKey(1) & 0xFF

        # --- Log on SPACE ---
        if key == ord(" "):
            if not body_info or not face_info:
                print("\n[Log] Nothing to log — need at least 1 body and 1 face in frame.")
            else:
                sample_count += 1
                distance_note = input(f"\n[Sample {sample_count}] Enter distance note (e.g. '2m_left'): ").strip()
                for (tid, body_cx_cam1, body_cx_cam2_scaled, bev_X, bev_Z) in body_info:
                    best_face_cx = min(face_info, key=lambda f: abs(f[0] - body_cx_cam2_scaled))[0]
                    offset = abs(best_face_cx - body_cx_cam2_scaled)
                    writer.writerow([
                        sample_count, distance_note,
                        round(body_cx_cam1, 1), round(body_cx_cam2_scaled, 1),
                        round(best_face_cx, 1),
                        round(offset, 1),
                        round(bev_X, 3) if bev_X is not None else "",
                        round(bev_Z, 3) if bev_Z is not None else ""
                    ])
                    print(f"  Logged ID{tid}: body_cx_cam2={int(body_cx_cam2_scaled)}  "
                          f"face_cx={int(best_face_cx)}  offset={int(offset)}px  "
                          f"({distance_note})")
                csv_file.flush()

        elif key == ord("q"):
            break

    # --- Cleanup ---
    picam1.stop()
    picam2.stop()
    cv2.destroyAllWindows()
    csv_file.close()

    print(f"\n\nCalibration complete. {sample_count} samples saved to:")
    print(f"  {CSV_PATH}")
    print("\nLook at the 'horiz_offset_px' column.")
    print("The maximum value across all positions/distances is a good upper bound")
    print("for MAX_HORIZ_MATCH_PX in main.py.")


if __name__ == "__main__":
    main()
