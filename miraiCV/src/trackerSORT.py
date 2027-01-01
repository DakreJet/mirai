import numpy as np
from scipy.optimize import linear_sum_assignment


# =============================================================================
# Kalman Filter
# =============================================================================

class KalmanFilter:
    """
    Kalman filter for tracking a bounding box in [x1, y1, x2, y2] format.

    State vector (8 dimensions):
        [x1, y1, x2, y2, vx1, vy1, vx2, vy2]
        - x1, y1, x2, y2 : bounding box corners
        - vx1, vy1, vx2, vy2 : velocities of each corner

    Observation vector (4 dimensions):
        [x1, y1, x2, y2] — only position is observed, not velocity
    """

    def __init__(self, bbox):
        # State transition matrix (constant velocity model)
        # x_new = x + vx, y_new = y + vy (velocities unchanged)
        self.F = np.eye(8)
        self.F[0, 4] = 1  # x1 += vx1
        self.F[1, 5] = 1  # y1 += vy1
        self.F[2, 6] = 1  # x2 += vx2
        self.F[3, 7] = 1  # y2 += vy2

        # Observation matrix — we only observe position (first 4 of 8 states)
        self.H = np.zeros((4, 8))
        self.H[:4, :4] = np.eye(4)

        # Process noise covariance — how much we trust the motion model
        self.Q = np.eye(8)
        self.Q[4:, 4:] *= 0.01  # low noise on velocity

        # Observation noise covariance — how much we trust detections
        self.R = np.eye(4) * 10.0

        # Initial state covariance — high uncertainty at start
        self.P = np.eye(8) * 100.0
        self.P[4:, 4:] *= 1000.0  # very uncertain about initial velocity

        # Initial state — bbox with zero velocity
        self.x = np.zeros((8, 1))
        self.x[:4, 0] = bbox

    def predict(self):
        """Predict next state using motion model."""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:4, 0]

    def update(self, bbox):
        """Correct state with new observation."""
        z = np.array(bbox).reshape(4, 1)

        # Kalman gain
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        # Update state and covariance
        self.x = self.x + K @ (z - self.H @ self.x)
        self.P = (np.eye(8) - K @ self.H) @ self.P

        return self.x[:4, 0]

    @property
    def bbox(self):
        """Return current bbox estimate."""
        return self.x[:4, 0]


# =============================================================================
# IoU helper
# =============================================================================

def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)

    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    unionArea = boxAArea + boxBArea - interArea

    if unionArea == 0:
        return 0

    return interArea / unionArea


def compute_iou_matrix(tracks, detections):
    """
    Computes IoU between every track-detection pair.
    Returns a matrix of shape (n_tracks, n_detections).
    Uses Kalman-predicted bbox for each track.
    """
    iou_matrix = np.zeros((len(tracks), len(detections)))
    for t, track in enumerate(tracks):
        for d, det in enumerate(detections):
            iou_matrix[t, d] = compute_iou(track.predicted_bbox, det["bbox"])
    return iou_matrix


# =============================================================================
# Track
# =============================================================================

class Track:
    def __init__(self, track_id, bbox):
        self.id            = track_id
        self.kf            = KalmanFilter(bbox)
        self.bbox          = np.array(bbox, dtype=float)
        self.age           = 0
        self.missed_frames = 0

        # Predicted bbox — set during tracker update, used for matching
        self.predicted_bbox = self.bbox.copy()

    def predict(self):
        """Advance Kalman filter and store predicted bbox."""
        self.predicted_bbox = self.kf.predict()
        self.age += 1

    def update(self, bbox):
        """Update track with matched detection."""
        self.bbox          = self.kf.update(bbox)
        self.missed_frames = 0

    def mark_missed(self):
        """Called when no detection matched this track."""
        self.missed_frames += 1
        # Use predicted position as current bbox when missed
        self.bbox = self.predicted_bbox


# =============================================================================
# MultiObjectTracker (SORT)
# =============================================================================

class MultiObjectTracker:
    def __init__(self, iou_threshold=0.3, max_missed=10):
        self.next_id       = 0
        self.tracks        = []
        self.iou_threshold = iou_threshold
        self.max_missed    = max_missed

    def update(self, detections):
        # --- Step 1: Predict new positions for all existing tracks ---
        for track in self.tracks:
            track.predict()

        if len(self.tracks) == 0:
            # No existing tracks — create new ones for all detections
            for det in detections:
                self.tracks.append(Track(self.next_id, det["bbox"]))
                self.next_id += 1
            return self.tracks

        if len(detections) == 0:
            # No detections — mark all tracks as missed
            for track in self.tracks:
                track.mark_missed()
            self.tracks = [t for t in self.tracks if t.missed_frames < self.max_missed]
            return self.tracks

        # --- Step 2: Build IoU matrix and run Hungarian algorithm ---
        iou_matrix = compute_iou_matrix(self.tracks, detections)

        # Hungarian algorithm minimizes cost, so we use 1 - IoU as cost
        cost_matrix = 1 - iou_matrix
        track_indices, det_indices = linear_sum_assignment(cost_matrix)

        # --- Step 3: Process matches ---
        matched_tracks = set()
        matched_dets   = set()

        for t_idx, d_idx in zip(track_indices, det_indices):
            iou = iou_matrix[t_idx, d_idx]
            if iou >= self.iou_threshold:
                # Good match — update track with detection
                self.tracks[t_idx].update(detections[d_idx]["bbox"])
                matched_tracks.add(t_idx)
                matched_dets.add(d_idx)
            # If IoU is below threshold, treat both as unmatched

        # --- Step 4: Mark unmatched tracks as missed ---
        for t_idx, track in enumerate(self.tracks):
            if t_idx not in matched_tracks:
                track.mark_missed()

        # --- Step 5: Remove dead tracks ---
        self.tracks = [t for t in self.tracks if t.missed_frames < self.max_missed]

        # --- Step 6: Create new tracks for unmatched detections ---
        for d_idx, det in enumerate(detections):
            if d_idx not in matched_dets:
                self.tracks.append(Track(self.next_id, det["bbox"]))
                self.next_id += 1

        return self.tracks