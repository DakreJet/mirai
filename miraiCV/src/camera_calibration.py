import cv2
import numpy as np
import glob
from picamera2 import Picamera2

# Checkerboard settings
pattern_size = (10, 7)  # inner corners
square_size = 0.024     # meters (24 mm)

# Prepare object points (0,0,0), (1,0,0), ...
objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
objp *= square_size

objpoints = []
imgpoints = []

# cap = cv2.VideoCapture(3)

picam2 = Picamera2()
picam2.start

print("Press SPACE to capture image. Press Q to quit.")

while True:
    # ret, frame = picam2.capture_arrays()
    # if not ret:
    #     break
    
    frame = picam2.capture_array()
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    ret_corners, corners = cv2.findChessboardCorners(gray, pattern_size, None)

    display = frame.copy()

    if ret_corners:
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

#  cap.release()
cv2.destroyAllWindows()

# Calibration
ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
    objpoints, imgpoints, gray.shape[::-1], None, None
)

print("Camera Matrix:\n", camera_matrix)
print("Distortion Coefficients:\n", dist_coeffs)

# Reprojection error
mean_error = 0
for i in range(len(objpoints)):
    imgpoints2, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs)
    error = cv2.norm(imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
    mean_error += error

print("Mean Reprojection Error:", mean_error / len(objpoints))
