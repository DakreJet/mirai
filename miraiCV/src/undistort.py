import cv2
import numpy as np
from picamera2 import Picamera2

# ===== Calibration results (TEST 4) =====

camera_matrix = np.array([
    [800.0911603, 0, 783.85884608],
    [0, 799.43781479, 660.35632],
    [0, 0, 1]
])

dist_coeffs = np.array([
    [-0.32344328, 0.11343689, -0.00010234, -0.00003357, -0.01900947]
])

# Camera resolution
width = 1640
height = 1232

# ===== Initialize camera =====

picam2 = Picamera2()

config = picam2.create_preview_configuration(
    main={"format": "RGB888", "size": (width, height)}
)

picam2.configure(config)
picam2.start()

# Precompute optimal camera matrix
new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
    camera_matrix, dist_coeffs, (width, height), 1, (width, height)
)

print("Press Q to quit")

while True:

    frame = picam2.capture_array()

    # # Convert RGB ? BGR for OpenCV
    # frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    # Undistort frame
    undistorted = cv2.undistort(
        frame,
        camera_matrix,
        dist_coeffs,
        None,
        new_camera_matrix
    )

    # Optional crop
    x, y, w, h = roi
    undistorted = undistorted[y:y+h, x:x+w]

    # Resize for easier viewing
    display_original = cv2.resize(frame, (820, 616))
    display_undistorted = cv2.resize(undistorted, (820, 616))

    combined = np.hstack((display_original, display_undistorted))

    cv2.imshow("Original (left) | Undistorted (right)", combined)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
