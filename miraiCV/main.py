from src.detector import HumanDetector
from src.tracker import MultiObjectTracker
from src.face_detector import FaceDetector
from src.face_recognizer import FaceRecognizer
# from src.bev_visualizer import BEVVisualizer
from src.bev_visualizer_fixed_x import BEVVisualizer
from src.session_logger import SessionLogger
from src.tcp_sender import DetectionSender
from src.identity_utils import get_person_role, get_majority_vote, try_save_unknown
import src.identity_utils as identity_utils
from src.face_pipeline import match_faces_to_tracks
import src.face_pipeline as face_pipeline
# from src.face_pipeline_width import match_faces_to_tracks
# import src.face_pipeline_width as face_pipeline
from src.action import get_action, select_target
import src.action as action_module
from src.lanyard_detector import LanyardDetector
from src.web_view import WebView
import src.verify as verify
import cv2
import time
import math
import numpy as np
import os
import json
from datetime import datetime
from picamera2 import Picamera2

# --- Flags ---
HEADLESS           = True
WEB_VIEW           = True
WEB_PORT_NARROW    = 8090
WEB_PORT_FISHEYE   = 8091
LOGGING            = True
CAM1_ENABLED       = True   # human detection, tracking, BEV position estimation
FACE_RECOG_ENABLED = True   # face detection + recognition (Camera 2)
LANYARD_ENABLED    = True

FACE_STAFF_CONF  = 0.55
LANYARD_MIN_CONF = 0.50
LANYARD_INTERVAL = 4

# --- Recognition voting config ---
VOTE_BUFFER_SIZE = 5
VOTE_MAJORITY    = 3
VOTE_MIN_CONF    = 0.6
RECOG_INTERVAL   = 6

# --- Horizontal matching config ---
MAX_HORIZ_MATCH_PX = 150

# --- Target locking config ---
TARGET_REACQUIRE_FRAMES = 30

# --- Pending timeout config ---
# Should be at least VOTE_BUFFER_SIZE * RECOG_INTERVAL to give voting a fair chance.
PENDING_TIMEOUT_FRAMES = VOTE_BUFFER_SIZE * RECOG_INTERVAL * 2   # = 60 frames

# --- Unknown face capture config ---
BASE_DIR          = os.path.dirname(os.path.abspath(__file__))
UNKNOWN_DIR       = os.path.join(BASE_DIR, "faces", "unknown")
SNAPSHOTS_DIR     = os.path.join(BASE_DIR, "snapshots")
UNKNOWN_MAX_SAVES = 15
UNKNOWN_INTERVAL  = 17
UNKNOWN_MIN_CONF  = 0.3

# --- Database path ---
DB_PATH = os.path.join(BASE_DIR, "database", "database.db")

# --- TCP sender config ---
TCP_HOST = '192.168.0.2'
TCP_PORT = 5005
TCP_SEND_INTERVAL = 3

# =============================================================================
# Camera 1 - IMX219-160 (wide FOV)
# Role: human detection, tracking, BEV position estimation ONLY
# =============================================================================
SCALE       = 0.5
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
BEV_HEIGHT   = 0.498
BEV_TILT_DEG = 12.6

# =============================================================================
# Camera 2 - narrow FOV (IMX219 without wide lens)
# Role: face detection + recognition ONLY
# =============================================================================
SCALE2 = 0.75
CAM2_MATRIX  = np.array([[1.26886184e+03  * SCALE2,  0.0,                   8.27774756e+02 * SCALE2],
                          [0.0,                   1.26825185e+03 * SCALE2,  6.26629805e+02 * SCALE2],
                          [0.0,                   0.0,                   1.0          ]])
CAM2_DIST    = np.array([[1.99214797e-01, -5.64464341e-01,
                           5.45786115e-04, 1.70060221e-04, 4.38540113e-01]])
# CAM2_W, CAM2_H = 1640, 1232
CAM2_W, CAM2_H = 1230, 929
# CAM2_W, CAM2_H = 820, 616

# =============================================================================
# Action state config
#
# LATERAL_MARGIN = 0.75 means we start rotating when the person is at 75% of
# Camera 2's half-FOV — giving a buffer before they actually leave the frame.
#
# To tune: run the system and watch the angle values in terminal output.
# Walk to the edge of Camera 2's visible area, note the angle at which
# recognition starts failing, and set the threshold just below that.
# =============================================================================
LATERAL_MARGIN = 0.68   # fraction of half-FOV to use as threshold

# Computed at startup from Camera 2 intrinsics — do not set manually
CAM2_HALF_FOV_DEG       = math.degrees(math.atan2(CAM2_W / 2, CAM2_MATRIX[0, 0]))
LATERAL_ANGLE_THRESHOLD = CAM2_HALF_FOV_DEG * LATERAL_MARGIN

print(f"[Config] Camera 2 half-FOV: {CAM2_HALF_FOV_DEG:.1f}°  "
      f"| Lateral threshold: {LATERAL_ANGLE_THRESHOLD:.1f}°")
print(f"[Config] CAM1_ENABLED={CAM1_ENABLED}  FACE_RECOG_ENABLED={FACE_RECOG_ENABLED}")

# --- Inject config into modules ---
identity_utils.configure(
    db_path           = DB_PATH,
    vote_buffer_size  = VOTE_BUFFER_SIZE,
    vote_majority     = VOTE_MAJORITY,
    vote_min_conf     = VOTE_MIN_CONF,
    unknown_max_saves = UNKNOWN_MAX_SAVES,
    unknown_interval  = UNKNOWN_INTERVAL,
    unknown_min_conf  = UNKNOWN_MIN_CONF
)

face_pipeline.configure(
    cam1_h             = CAM1_H,
    cam2_h             = CAM2_H,
    cam2_w             = CAM2_W,
    max_horiz_match_px = MAX_HORIZ_MATCH_PX
)

action_module.configure(
    lateral_angle_threshold = LATERAL_ANGLE_THRESHOLD,
    pending_timeout_frames  = PENDING_TIMEOUT_FRAMES
)

verify.configure(
    face_staff_conf  = FACE_STAFF_CONF,
    lanyard_min_conf = LANYARD_MIN_CONF
)


# =============================================================================
# Main
# =============================================================================

def main():
    # --- Camera 1 modules ---
    if CAM1_ENABLED:
        detector = HumanDetector()
        tracker  = MultiObjectTracker()
        bev      = BEVVisualizer(
            fx       = BEV_FX,
            fy       = BEV_FY,
            cx       = BEV_CX,
            cy       = BEV_CY,
            height   = BEV_HEIGHT,
            tilt_deg = BEV_TILT_DEG
        )

    session_logger = SessionLogger()
    sender         = DetectionSender(TCP_HOST, TCP_PORT)
    views          = (WebView(WEB_PORT_FISHEYE), WebView(WEB_PORT_NARROW)) if WEB_VIEW else None
    if views:
        print(f"[Web] fisheye on port {WEB_PORT_FISHEYE}, narrow on port {WEB_PORT_NARROW}")

    # --- Camera 2 modules ---
    if FACE_RECOG_ENABLED:
        face_detector = FaceDetector()
        recognizer    = FaceRecognizer()

    lanyard = LanyardDetector() if LANYARD_ENABLED else None

    # --- Undistortion maps ---
    if CAM1_ENABLED:
        cam1_new_matrix, _ = cv2.getOptimalNewCameraMatrix(
            CAM1_MATRIX, CAM1_DIST, (CAM1_W, CAM1_H), 0, (CAM1_W, CAM1_H)
        )
        cam1_map1, cam1_map2 = cv2.initUndistortRectifyMap(
            CAM1_MATRIX, CAM1_DIST, None, cam1_new_matrix, (CAM1_W, CAM1_H), cv2.CV_16SC2
        )

    cam1_valid = None
    hole_contours = []
    hole_mask = cv2.imread(os.path.join(BASE_DIR, "fisheye_mask.png"), cv2.IMREAD_GRAYSCALE)
    if hole_mask is not None and hole_mask.shape == (CAM1_H, CAM1_W):
        cam1_valid = hole_mask > 127
        hole_contours, _ = cv2.findContours((cam1_valid * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        print(f"[Fisheye] shell hole mask loaded, {100 * cam1_valid.mean():.0f}% of the picture usable")

    if FACE_RECOG_ENABLED:
        cam2_new_matrix, _ = cv2.getOptimalNewCameraMatrix(
            CAM2_MATRIX, CAM2_DIST, (CAM2_W, CAM2_H), 0, (CAM2_W, CAM2_H)
        )
        cam2_map1, cam2_map2 = cv2.initUndistortRectifyMap(
            CAM2_MATRIX, CAM2_DIST, None, cam2_new_matrix, (CAM2_W, CAM2_H), cv2.CV_16SC2
        )

    # --- Folder setup ---
    os.makedirs(UNKNOWN_DIR, exist_ok=True)
    os.makedirs(SNAPSHOTS_DIR, exist_ok=True)
    session_dir = os.path.join(UNKNOWN_DIR, datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))

    known_track_ids = set()
    face_logged_ids = set()
    scale_x         = CAM2_W / CAM1_W

    # --- Target locking state ---
    target_id         = None
    target_lost_frame = None

    # --- Camera init ---
    if CAM1_ENABLED:
        picam1 = Picamera2(0)
        picam1.configure(picam1.create_preview_configuration(
            main={"format": "BGR888", "size": (CAM1_W, CAM1_H)}
        ))
        picam1.start()

    if FACE_RECOG_ENABLED:
        picam2 = Picamera2(1)
        picam2.configure(picam2.create_preview_configuration(
            main={"format": "BGR888", "size": (CAM2_W, CAM2_H)}
        ))
        picam2.start()

    prev_time   = 0
    frame_count = 0

    while True:
        frame_count += 1

        # --- Capture ---
        if CAM1_ENABLED:
            frame1 = picam1.capture_array()
            frame1 = cv2.cvtColor(frame1, cv2.COLOR_RGB2BGR)
            frame1 = cv2.remap(frame1, cam1_map1, cam1_map2, cv2.INTER_LINEAR)

        if FACE_RECOG_ENABLED:
            frame2 = picam2.capture_array()
            frame2 = cv2.cvtColor(frame2, cv2.COLOR_RGB2BGR)
            frame2 = cv2.remap(frame2, cam2_map1, cam2_map2, cv2.INTER_LINEAR)
            frame2_display = frame2.copy()

        current_time = time.time()
        fps          = 1 / (current_time - prev_time) if prev_time != 0 else 0
        prev_time    = current_time

        # =====================================================================
        # Camera 1 pipeline — detection + tracking + BEV
        # =====================================================================
        if CAM1_ENABLED:
            detections, _, _ = detector.detect(frame1)
            tracks            = tracker.update(detections.copy())

            current_track_ids = {t.id for t in tracks}
            for track in tracks:
                if track.id not in known_track_ids:
                    known_track_ids.add(track.id)
                    track.name       = "pending"
                    track.confidence = 0.0

            lost_ids = known_track_ids - current_track_ids
            for lost_id in lost_ids:
                known_track_ids.discard(lost_id)
                if LOGGING:
                    session_logger.end_session(lost_id)
                    face_logged_ids.discard(lost_id)
        else:
            tracks            = []
            current_track_ids = set()

        # =====================================================================
        # Target locking
        # =====================================================================
        if CAM1_ENABLED:
            if target_id is not None:
                if target_id in current_track_ids:
                    target_lost_frame = None
                else:
                    if target_lost_frame is None:
                        target_lost_frame = frame_count
                    if frame_count - target_lost_frame >= TARGET_REACQUIRE_FRAMES:
                        print(f"[Target] ID {target_id} lost, reselecting.")
                        target_id         = None
                        target_lost_frame = None

            if target_id is None and tracks:
                target_id = select_target(tracks, bev)
                if target_id is not None:
                    print(f"[Target] Locked onto ID {target_id}")

        # =====================================================================
        # Camera 2 pipeline — face detection + recognition
        # When CAM1_ENABLED=False: detects and recognizes without track matching.
        # When CAM1_ENABLED=True:  matches faces to target track only.
        # =====================================================================
        if FACE_RECOG_ENABLED and frame_count % RECOG_INTERVAL == 0:
            faces_cam2 = []

            for face_visible, face_bbox_full in face_detector.detect_all(frame2):
                if not face_visible:
                    continue
                fx1, fy1, fx2, fy2 = face_bbox_full
                face_roi = frame2[fy1:fy2, fx1:fx2]
                if face_roi.size == 0:
                    continue
                faces_cam2.append((face_bbox_full, face_roi))
                cv2.rectangle(frame2_display, (fx1, fy1), (fx2, fy2), (0, 255, 0), 2)
                cv2.putText(frame2_display, "FACE",
                    (fx1, fy1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            if CAM1_ENABLED and tracks:
                # Match faces to target track only
                target_tracks = [t for t in tracks if t.id == target_id]
                matched       = match_faces_to_tracks(target_tracks, faces_cam2, scale_x)
                face_boxes    = {id(roi): bbox for bbox, roi in faces_cam2}

                for track in target_tracks:
                    face_roi = matched.get(track.id)
                    if face_roi is None:
                        continue
                    track.face_bbox  = face_boxes.get(id(face_roi))
                    track.face_frame = frame_count

                    name_rec, confidence = recognizer.recognize(face_roi)

                    if not hasattr(track, "vote_buffer"):
                        track.vote_buffer = []

                    # Reset vote buffer when transitioning from unrecognized back
                    # to attempting recognition — but only once when the buffer is
                    # full, so votes can accumulate properly before the next reset.
                    if getattr(track, "name", "pending") == "unrecognized" \
                            and name_rec != "unknown" \
                            and len(track.vote_buffer) >= VOTE_BUFFER_SIZE:
                        track.vote_buffer = []

                    track.vote_buffer.append((name_rec, confidence))
                    if len(track.vote_buffer) > VOTE_BUFFER_SIZE:
                        track.vote_buffer.pop(0)

                    track.confidence = confidence

                    voted_name, voted_conf = get_majority_vote(track.vote_buffer)

                    if voted_name is not None and voted_name != "unknown":
                        # Fix: remove confidence gate — majority vote is already
                        # the confidence check. Always update name and session.
                        track.name       = voted_name
                        track.confidence = voted_conf

                        # Fix: start session BEFORE update_identity so the
                        # session exists in the database when update fires.
                        if LOGGING and track.id not in face_logged_ids:
                            timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                            filename  = f"{timestamp}_{voted_name}_{track.id}.jpg"
                            snap_path = os.path.join(SNAPSHOTS_DIR, filename)
                            cv2.imwrite(snap_path, face_roi)
                            session_logger.start_session(track.id, snap_path)
                            face_logged_ids.add(track.id)

                        if LOGGING:
                            session_logger.update_identity(track.id, voted_name, voted_conf)

                        new_role = get_person_role(voted_name)
                        if new_role in verify.STAFF_ROLES \
                                and voted_conf >= verify.FACE_STAFF_CONF \
                                and track.id == target_id:
                            track.staff = True
                            print(f"[Target] ID {target_id} confirmed staff ({voted_name}), "
                                  f"releasing lock.")
                            target_id = select_target(tracks, bev)
                            if target_id is not None:
                                print(f"[Target] Reselected ID {target_id}")
                            else:
                                print("[Target] No valid target found after reselection.")

                    elif len(track.vote_buffer) >= VOTE_BUFFER_SIZE:
                        if getattr(track, "name", "pending") == "pending":
                            track.name = "unrecognized"
                            if LOGGING and track.id not in face_logged_ids:
                                timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                                filename  = f"{timestamp}_unrecognized_{track.id}.jpg"
                                snap_path = os.path.join(SNAPSHOTS_DIR, filename)
                                cv2.imwrite(snap_path, face_roi)
                                session_logger.start_session(track.id, snap_path)
                                face_logged_ids.add(track.id)

                    try_save_unknown(track, face_roi, frame_count, session_dir)

            elif not CAM1_ENABLED and faces_cam2:
                # Camera 1 off — just run recognition on detected faces directly
                for face_bbox_full, face_roi in faces_cam2:
                    name_rec, confidence = recognizer.recognize(face_roi)
                    fx1, fy1, fx2, fy2 = face_bbox_full
                    label = f"{name_rec} ({confidence:.2f})"
                    cv2.putText(frame2_display, label,
                        (fx1, fy2 + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        if CAM1_ENABLED and LANYARD_ENABLED and target_id is not None \
                and frame_count % LANYARD_INTERVAL == 0:
            target = next((t for t in tracks if t.id == target_id), None)
            if target is not None:
                face_bbox = getattr(target, "face_bbox", None)
                fresh     = frame_count - getattr(target, "face_frame", -10**9) <= RECOG_INTERVAL
                crop = None
                if FACE_RECOG_ENABLED and face_bbox is not None and fresh:
                    crop = verify.torso_crop_cam2(frame2, face_bbox)
                if crop is not None:
                    lanyard_conf, _ = lanyard.detect(crop)
                    verify.add_lanyard_vote(target, lanyard_conf)
                    target.lanyard_seen = (lanyard_conf, face_bbox, frame_count)

        if CAM1_ENABLED:
            for track in tracks:
                role = get_person_role(getattr(track, "name", "pending"))
                face_staff, face_checked, face_conf = verify.face_state(
                    track, role, PENDING_TIMEOUT_FRAMES, frame_count)
                has_lanyard, lanyard_checked, lanyard_conf = verify.lanyard_state(track)
                if not FACE_RECOG_ENABLED:
                    face_checked = True
                if not LANYARD_ENABLED:
                    lanyard_checked = True
                track.staff   = face_staff or has_lanyard
                track.verdict = verify.verdict(face_staff, face_checked, has_lanyard, lanyard_checked)
                track.factors = {
                    "face_conf":    face_conf,
                    "face_staff":   face_staff,
                    "lanyard_conf": lanyard_conf,
                    "lanyard":      has_lanyard,
                    "checked":      face_checked and lanyard_checked,
                    "verdict":      track.verdict,
                }

            target = next((t for t in tracks if t.id == target_id), None)
            if target is not None and target.staff:
                print(f"[Target] ID {target_id} staff (face {target.factors['face_conf']:.2f}, "
                      f"lanyard {target.factors['lanyard_conf']:.2f}), releasing lock.")
                target_id = select_target(tracks, bev)

        # =====================================================================
        # Per-track drawing (Camera 1 only)
        # =====================================================================
        if CAM1_ENABLED:
            if hole_contours:
                cv2.drawContours(frame1, hole_contours, -1, (255, 0, 255), 1)
            for track in tracks:
                if LOGGING:
                    session_logger.tick(track.id, frame_count)

                x1, y1, x2, y2 = map(int, track.bbox)
                u = (x1 + x2) // 2
                v = y2

                name       = getattr(track, "name", "pending")
                confidence = getattr(track, "confidence", 0.0)
                is_target  = (track.id == target_id)

                if name not in ("pending", "unrecognized"):
                    color = (0, 255, 0)
                elif name == "unrecognized":
                    color = (0, 255, 255)
                else:
                    color = (200, 200, 200)

                cv2.rectangle(frame1, (x1, y1), (x2, y2), color, 3 if is_target else 2)

                face_bbox = getattr(track, "face_bbox", None)
                if frame_count - getattr(track, "face_frame", -10**9) > RECOG_INTERVAL:
                    face_bbox = None
                track.cam = verify.camera_distance(
                    track, bev, CAM1_H, face_bbox, CAM2_MATRIX[0, 0], BEV_FY, cam1_valid)
                cam_z, dist_src = track.cam[1], track.cam[2]
                dist_label = f"cam {cam_z:.1f}m ({dist_src})" if cam_z is not None else "cam -"
                fb = sender.lidar_for(track.id)
                if fb is not None:
                    lid = f"{fb['lidar']:.1f}m" if fb.get('lidar') is not None else "-"
                    dist_label += f" | lidar {lid} {'MATCH' if fb.get('match') else 'NO MATCH'}"

                target_marker = " [T]" if is_target else ""
                if name not in ("pending", "unrecognized"):
                    id_label = f"{name} ({confidence}){target_marker}"
                elif name == "unrecognized":
                    id_label = f"Visitor ID {track.id}{target_marker}"
                else:
                    id_label = f"Pending ID {track.id}{target_marker}"
                id_label += f" {getattr(track, 'verdict', 'pending').upper()}"

                cv2.putText(frame1, id_label,
                            (x1, y1 - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
                cv2.putText(frame1, dist_label,
                            (x1, y1 - 6),  cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 0), 2)

            if not HEADLESS:
                bev_map = bev.draw_bev(tracks)
                cv2.imshow("Top Down BEV", bev_map)

        # =====================================================================
        # Terminal output + TCP send
        # =====================================================================
        if CAM1_ENABLED and tracks:
            print(f"\n=== Frame {frame_count} ===")

            persons_out = []

            for track in tracks:
                t_name    = getattr(track, "name", "pending")
                t_role    = get_person_role(t_name)
                is_target = (track.id == target_id)
                marker    = " << TARGET" if is_target else ""

                action, angle = get_action(track, bev, frame_count)

                u      = (int(track.bbox[0]) + int(track.bbox[2])) // 2
                v      = int(track.bbox[3])
                result = bev.pixel_to_ground(u, v)

                if result is not None:
                    X, Z = result
                    print(f"  ID {track.id:<3} | {t_name:<14} | {t_role:<10} | "
                          f"X={X:+.2f}m Z={Z:.2f}m | angle={angle:+.1f}° | "
                          f"action: {action}{marker}")
                    person_data = {
                        "id":     track.id,
                        "name":   t_name,
                        "role":   t_role,
                        "X":      round(X, 3),
                        "Z":      round(Z, 3),
                        "angle":  round(angle, 1),
                        "action": action
                    }
                else:
                    print(f"  ID {track.id:<3} | {t_name:<14} | {t_role:<10} | "
                          f"position: out of range | action: {action}{marker}")
                    person_data = {
                        "id":     track.id,
                        "name":   t_name,
                        "role":   t_role,
                        "X":      None,
                        "Z":      None,
                        "angle":  None,
                        "action": action
                    }

                cam_x, cam_z, dist_src = getattr(track, "cam", (None, None, None))
                person_data.update(getattr(track, "factors", {}))
                person_data.update({
                    "cam_x":    round(cam_x, 3) if cam_x is not None else None,
                    "cam_z":    round(cam_z, 3) if cam_z is not None else None,
                    "dist_src": dist_src,
                })
                if is_target:
                    f = person_data
                    print(f"      face {f.get('face_conf', 0):.2f} staff={f.get('face_staff')} | "
                          f"lanyard {f.get('lanyard_conf', 0):.2f} {f.get('lanyard')} | "
                          f"dist {f['cam_z']} ({dist_src}) | {f.get('verdict')}")

                person_data["target"] = is_target
                persons_out.append(person_data)

            if frame_count % TCP_SEND_INTERVAL == 0:
                sender.send({
                    "timestamp": time.time(),
                    "frame":     frame_count,
                    "persons":   persons_out
                })
        elif CAM1_ENABLED and frame_count % TCP_SEND_INTERVAL == 0:
            sender.send({"timestamp": time.time(), "frame": frame_count, "persons": []})

        # --- Display ---
        if CAM1_ENABLED:
            cv2.putText(frame1, f"FPS: {int(fps)}",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            target_label = f"Target: ID {target_id}" if target_id is not None else "Target: none"
            cv2.putText(frame1, target_label,
                        (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

        if FACE_RECOG_ENABLED:
            cv2.putText(frame2_display, f"FPS: {int(fps)}",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            target = next((t for t in tracks if t.id == target_id), None) if CAM1_ENABLED else None
            seen = getattr(target, "lanyard_seen", None) if target is not None else None
            if seen is not None and frame_count - seen[2] <= LANYARD_INTERVAL * 3:
                conf, fbox = seen[0], seen[1]
                has_card = conf >= verify.LANYARD_MIN_CONF
                tag = f"card {conf:.2f} -> STAFF" if has_card else f"card {conf:.2f} -> visitor"
                cv2.putText(frame2_display, tag, (fbox[0], min(CAM2_H - 10, fbox[3] + 40)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255) if has_card else (255, 255, 255), 3)

        if views and frame_count % 2 == 0:
            if CAM1_ENABLED:
                views[0].update(frame1)
            if FACE_RECOG_ENABLED:
                views[1].update(frame2_display)

        if not HEADLESS:
            if CAM1_ENABLED:
                cv2.imshow("Camera 1 - Detection + BEV", frame1)
            if FACE_RECOG_ENABLED:
                cv2.imshow("Camera 2 - Face Recognition", frame2_display)

        if not HEADLESS:
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    # --- Shutdown ---
    if CAM1_ENABLED:
        picam1.stop()
    if FACE_RECOG_ENABLED:
        picam2.stop()
    if not HEADLESS:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
