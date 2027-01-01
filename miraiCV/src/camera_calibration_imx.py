import cv2
import numpy as np
from picamera2 import Picamera2

# Checkerboard settings
pattern_size = (10, 7)  # inner corners
square_size = 0.024     # meters (24 mm)

# Prepare object points
objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
objp *= square_size

objpoints = []
imgpoints = []

# Initialize camera
picam2 = Picamera2(1)
config = picam2.create_preview_configuration(
    main={"format": "BGR888", "size": (1640, 1232)}
)
picam2.configure(config)
picam2.start()

print("Press SPACE to capture image. Press Q to quit.")

while True:

    frame = picam2.capture_array()

    # Convert RGB ? BGR for OpenCV
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    ret_corners, corners = cv2.findChessboardCorners(gray, pattern_size, None)

    display = frame.copy()

    if ret_corners:
        # Improve corner accuracy
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1), criteria)

        cv2.drawChessboardCorners(display, pattern_size, corners, ret_corners)

    cv2.imshow("Calibration", display)

    key = cv2.waitKey(1)

    if key == ord(' '):
        if ret_corners:
            objpoints.append(objp)
            imgpoints.append(corners)
            print(f"Captured {len(objpoints)} images")
        else:
            print("Chessboard not detected!")

    if key == ord('q'):
        break

cv2.destroyAllWindows()

# Safety check
if len(objpoints) < 5:
    print("Not enough calibration images.")
    exit()

# Calibration
ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
    objpoints, imgpoints, gray.shape[::-1], None, None
)

print("Camera Matrix:\n", camera_matrix)
print("Distortion Coefficients:\n", dist_coeffs)

# Reprojection error
mean_error = 0
for i in range(len(objpoints)):
    imgpoints2, _ = cv2.projectPoints(
        objpoints[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs
    )

    error = cv2.norm(imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
    mean_error += error

print("Mean Reprojection Error:", mean_error / len(objpoints))

