import cv2
import os
import sqlite3
import numpy as np
import time
from datetime import datetime

# --- FOR RASPICAM ---
from picamera2 import Picamera2

# --- Use same FaceDetector as main.py (MediaPipe) ---
from face_detector import FaceDetector

BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH   = os.path.join(BASE_DIR, "database", "database.db")
FACES_DIR = os.path.join(BASE_DIR, "faces", "known")

# Proportional padding around the face bbox at save time.
# 0.3 = 30% of face width/height added on each side  scales with distance.
FACE_BBOX_PADDING_RATIO = 0.05

# All saved enrollment photos are resized to this fixed square size.
# Ensures dlib always gets consistent resolution regardless of capture distance.
ENROLLMENT_SIZE = 300   # pixels (square)

# Auto-capture interval in seconds  saves a photo whenever a face is detected
# and this many seconds have passed since the last save.
AUTO_CAPTURE_INTERVAL = 2.0

# --- Camera + undistortion config (must match main.py) ---
SCALE        = 1
IMG_W, IMG_H = 1640, 1232
# IMG_W, IMG_H = 820, 616
# CAMERA_MATRIX = np.array([[800.0911603  * SCALE,  0.0,                   783.85884608 * SCALE],
                           # [0.0,                   799.43781479 * SCALE,  660.35632    * SCALE],
                           # [0.0,                   0.0,                   1.0          ]])
# DIST_COEFFS   = np.array([[-3.23443280e-01,  1.13436887e-01,
                            # -1.02341389e-04, -3.35742602e-05, -1.90094697e-02]])

CAMERA_MATRIX  = np.array([[1.26886184e+03  * SCALE,  0.0,                   8.27774756e+02 * SCALE],
                          [0.0,                   1.26825185e+03 * SCALE,  6.26629805e+02    * SCALE],
                          [0.0,                   0.0,                   1.0          ]])
DIST_COEFFS    = np.array([[1.99214797e-01, -5.64464341e-01,
                           5.45786115e-04, 1.70060221e-04, 4.38540113e-01]])

# =============================================================================
# Database helpers
# =============================================================================

def get_db_connection():
    return sqlite3.connect(DB_PATH)


def find_person_by_name(name):
    conn   = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT id FROM persons WHERE LOWER(name)=LOWER(?)", (name,))
    result = cursor.fetchone()
    conn.close()
    return result


def get_all_roles():
    conn   = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT id, name FROM roles ORDER BY id")
    roles  = cursor.fetchall()
    conn.close()
    return roles


def create_person(name, gender, role_id):
    conn   = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO persons (name, gender, role_id, created_at)
        VALUES (?, ?, ?, ?)
    """, (name, gender, role_id, datetime.now().isoformat()))
    person_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return person_id


def add_photo(person_id, path):
    conn   = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO photos (person_id, file_path, captured_at)
        VALUES (?, ?, ?)
    """, (person_id, os.path.normpath(path), datetime.now().isoformat()))
    conn.commit()
    conn.close()

# =============================================================================
# Resize image
# =============================================================================

def resize_with_padding(image, target_size=300, pad_color=(0, 0, 0)):
    h, w = image.shape[:2]

    # Scale so the longest side = target_size
    scale = target_size / max(h, w)
    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # Pad to square
    pad_top    = (target_size - new_h) // 2
    pad_bottom = target_size - new_h - pad_top
    pad_left   = (target_size - new_w) // 2
    pad_right  = target_size - new_w - pad_left

    padded = cv2.copyMakeBorder(
        resized,
        pad_top, pad_bottom, pad_left, pad_right,
        cv2.BORDER_CONSTANT,
        value=pad_color
    )

    return padded

# =============================================================================
# Main capture loop
# =============================================================================

def capture_faces(name, person_id):

    save_dir = os.path.join(FACES_DIR, name.lower().replace(' ', '_'))
    os.makedirs(save_dir, exist_ok=True)

    # --- Precompute undistortion maps (same as main.py) ---
    new_cam_matrix, _ = cv2.getOptimalNewCameraMatrix(
        CAMERA_MATRIX, DIST_COEFFS, (IMG_W, IMG_H), 0, (IMG_W, IMG_H)
    )
    map1, map2 = cv2.initUndistortRectifyMap(
        CAMERA_MATRIX, DIST_COEFFS, None, new_cam_matrix, (IMG_W, IMG_H), cv2.CV_16SC2
    )

    # --- Same FaceDetector as main.py ---
    face_detector = FaceDetector()

    # --- FOR WEBCAM ---
    # cap = cv2.VideoCapture(0)

    # --- FOR RASPICAM ---
    picam2 = Picamera2(1)
    config = picam2.create_preview_configuration(
        main={"format": "BGR888", "size": (IMG_W, IMG_H)}
    )
    picam2.configure(config)
    picam2.start()

    existing_files = [f for f in os.listdir(save_dir) if f.lower().endswith(".jpg")]
    count      = len(existing_files)
    max_images = 100

    last_capture_time = 0.0   # timestamp of last auto-save

    print(f"\nAuto-capturing every {AUTO_CAPTURE_INTERVAL}s when face is detected.")
    print("Press Q to stop.\n")

    while True:
        # --- FOR WEBCAM ---
        # ret, frame = cap.read()
        # if not ret:
        #     break

        # --- FOR RASPICAM ---
        frame = picam2.capture_array()
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        # --- Apply same undistortion as main.py ---
        frame = cv2.remap(frame, map1, map2, cv2.INTER_LINEAR)

        # --- Face detection (same as main.py) ---
        face_visible, face_bbox = face_detector.detect(frame)
        face_detected = face_visible

        now = time.time()

        # --- Auto-capture when face detected and interval has passed ---
        if face_detected and face_bbox is not None:
            if now - last_capture_time >= AUTO_CAPTURE_INTERVAL:

                fx1, fy1, fx2, fy2 = face_bbox
                face_w = fx2 - fx1
                face_h = fy2 - fy1

                # Proportional padding  scales with face size at any distance
                pad_x = int(face_w * FACE_BBOX_PADDING_RATIO)
                pad_y = int(face_h * FACE_BBOX_PADDING_RATIO)

                fh, fw = frame.shape[:2]
                sx1 = max(0, fx1 - pad_x)
                sy1 = max(0, fy1 - pad_y)
                sx2 = min(fw, fx2 + pad_x)
                sy2 = min(fh, fy2 + pad_y)

                face_img = frame[sy1:sy2, sx1:sx2]

                if face_img.size != 0:
                    # Resize to uniform enrollment size
                    face_img = resize_with_padding(
                        face_img, 
                        ENROLLMENT_SIZE
                    )

                    filename = f"{name.lower()}_{count}.jpg"
                    filepath = os.path.normpath(os.path.join(save_dir, filename))

                    cv2.imwrite(filepath, face_img)
                    add_photo(person_id, filepath)

                    print(f"[{count+1}/{max_images}] Saved {filename} "
                          f"(crop: {face_w}x{face_h}px ? {ENROLLMENT_SIZE}x{ENROLLMENT_SIZE})")

                    count += 1
                    last_capture_time = now

        # --- Draw display ---
        display = frame.copy()

        if face_detected and face_bbox is not None:
            fx1, fy1, fx2, fy2 = face_bbox
            L, T, c = 15, 2, (0, 255, 0)
            cv2.line(display, (fx1, fy1), (fx1 + L, fy1), c, T)
            cv2.line(display, (fx1, fy1), (fx1, fy1 + L), c, T)
            cv2.line(display, (fx2, fy1), (fx2 - L, fy1), c, T)
            cv2.line(display, (fx2, fy1), (fx2, fy1 + L), c, T)
            cv2.line(display, (fx1, fy2), (fx1 + L, fy2), c, T)
            cv2.line(display, (fx1, fy2), (fx1, fy2 - L), c, T)
            cv2.line(display, (fx2, fy2), (fx2 - L, fy2), c, T)
            cv2.line(display, (fx2, fy2), (fx2, fy2 - L), c, T)

        # Countdown to next capture
        time_since = now - last_capture_time
        time_remaining = max(0.0, AUTO_CAPTURE_INTERVAL - time_since)

        h_f, w_f  = display.shape[:2]
        ind_color = (0, 255, 0) if face_detected else (0, 0, 255)
        ind_label = "FACE OK"  if face_detected else "NO FACE"
        cv2.rectangle(display, (w_f - 130, 8), (w_f - 8, 38), ind_color, -1)
        cv2.putText(display, ind_label, (w_f - 122, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)
        cv2.putText(display, f"Images: {count}/{max_images}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Show countdown only when face is visible
        if face_detected:
            cv2.putText(display, f"Next: {time_remaining:.1f}s",
                        (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.imshow("Face Registration", display)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        if count >= max_images:
            print(f"\nReached max {max_images} images.")
            break

    # --- FOR WEBCAM ---
    # cap.release()

    # --- FOR RASPICAM ---
    picam2.stop()
    cv2.destroyAllWindows()

    print(f"\nDone. Saved {count} images to '{save_dir}'.")


# =============================================================================
# Entry point
# =============================================================================

if __name__ == "__main__":

    print("\n=== Face Registration (Calibrated + MediaPipe + Auto-capture) ===")

    name = input("Name: ").strip()

    existing = find_person_by_name(name)

    if existing:
        print("\nPerson already exists.")
        print("1 - Add more photos")
        print("2 - Create new person")
        choice = input("Choice: ")

        if choice == "1":
            person_id = existing[0]
        else:
            gender = input("Gender (M/F): ")
            roles  = get_all_roles()
            print("\nAvailable roles:")
            for rid, rname in roles:
                print(f"  {rid} - {rname}")
            role_id   = int(input("Role ID: "))
            person_id = create_person(name, gender, role_id)
    else:
        gender = input("Gender (M/F): ")
        roles  = get_all_roles()
        print("\nAvailable roles:")
        for rid, rname in roles:
            print(f"  {rid} - {rname}")
        role_id   = int(input("Role ID: "))
        person_id = create_person(name, gender, role_id)

    capture_faces(name, person_id)

    print("\nRegistration complete.")
