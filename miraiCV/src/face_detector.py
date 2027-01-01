import cv2
import mediapipe as mp


FACE_BBOX_PADDING = 30  # pixels of padding around the face bounding box

# Minimum detected face width (px) to attempt Face Mesh orientation check.
# Below this the face is too small/distant for Face Mesh to work reliably.
# Approx corresponds to ~2m on Camera 2 at 820x616. Adjust if needed.
MESH_MIN_FACE_WIDTH = 80

# Lowest-Y filter: when multiple faces are detected, discard any whose center Y
# is more than this many pixels above the lowest (most bottom) face center.
# This rejects ceiling false positives, which always appear higher in frame
# than real faces. Tune tighter (e.g. 40) if the ceiling blob is clearly far
# above real faces, or looser (e.g. 120) if you risk filtering a short person
# standing behind a tall one.
CEILING_Y_MARGIN = 80  # pixels


class FaceDetector:
    def __init__(self, min_detection_confidence=0.5):
        # --- Haar Cascade (primary detector — works at distance) ---
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

        # scaleFactor: 1.05 = thorough scan, slightly slower. Raise to 1.1 if too slow.
        # minNeighbors: 5 = balanced false-positive rejection. Raise to 7 if still
        #               getting ghost detections, lower to 3 if missing distant faces.
        # minSize: (40, 40) filters small blobs. Lower to (20, 20) if 5m face is missed.
        self.scale_factor  = 1.06
        self.min_neighbors = 7
        self.min_size      = (40, 40)

        # Tracks the last known center of each detected face across frames.
        # Used to keep detections stable instead of jumping between faces.
        # Key: index of face in sorted order, Value: (cx, cy)
        self._last_centers = []

        # --- MediaPipe Face Mesh (used only for orientation on close faces) ---
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=4,
            refine_landmarks=False,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.5
        )

    def is_facing_camera(self, landmarks, image_width):
        """
        Landmark-based orientation check (used when face is close enough for Face Mesh).
        Returns True if nose is roughly centered between left and right cheeks.
        """
        LEFT_CHEEK  = 234
        RIGHT_CHEEK = 454
        NOSE_TIP    = 1

        left_x  = landmarks[LEFT_CHEEK].x * image_width
        right_x = landmarks[RIGHT_CHEEK].x * image_width
        nose_x  = landmarks[NOSE_TIP].x  * image_width

        center_x  = (left_x + right_x) / 2
        tolerance = abs(right_x - left_x) * 0.40  # adjust for stricter/looser check

        return abs(nose_x - center_x) < tolerance

    def _get_face_bbox_from_haar(self, x, y, fw, fh, image_width, image_height,
                                  padding=FACE_BBOX_PADDING):
        """Converts Haar (x, y, w, h) to padded (x1, y1, x2, y2), clamped to image bounds."""
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(image_width,  x + fw + padding)
        y2 = min(image_height, y + fh + padding)
        return x1, y1, x2, y2

    def _get_face_bbox_from_mesh(self, landmarks, image_width, image_height,
                                  padding=FACE_BBOX_PADDING):
        """Derives a bounding box from all 468 Face Mesh landmarks."""
        xs = [lm.x * image_width  for lm in landmarks]
        ys = [lm.y * image_height for lm in landmarks]
        x1 = max(0, int(min(xs)) - padding)
        y1 = max(0, int(min(ys)) - padding)
        x2 = min(image_width,  int(max(xs)) + padding)
        y2 = min(image_height, int(max(ys)) + padding)
        return x1, y1, x2, y2

    def _process_single_face(self, x, y, fw, fh, image, image_width, image_height):
        """
        Runs aspect ratio check, then Face Mesh (if close enough) on a single
        Haar detection. Returns (facing, face_bbox) or None if filtered out.
        """
        # --- False positive filter: real faces are roughly square ---
        aspect = fw / fh
        if not (0.75 < aspect < 1.3):
            return None

        # --- Close face: use Face Mesh for orientation + tighter bbox ---
        if fw >= MESH_MIN_FACE_WIDTH:
            rgb     = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(rgb)

            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark
                facing    = self.is_facing_camera(landmarks, image_width)
                face_bbox = self._get_face_bbox_from_mesh(
                    landmarks, image_width, image_height
                )
                return facing, face_bbox

            # Haar found it but Mesh couldn't fit — face is real, orientation unknown
            face_bbox = self._get_face_bbox_from_haar(x, y, fw, fh, image_width, image_height)
            return True, face_bbox

        # --- Distant face: Haar only, skip Mesh, assume facing camera ---
        face_bbox = self._get_face_bbox_from_haar(x, y, fw, fh, image_width, image_height)
        return True, face_bbox

    def detect(self, image):
        """
        Returns the single most stable face in frame as (facing, face_bbox).
        Uses _last_centers to avoid flickering between faces across frames.

            facing    → True if face visible AND facing camera, False otherwise
            face_bbox → (x1, y1, x2, y2) within the image, or None if no face found
        """
        results = self.detect_all(image)
        if not results:
            return False, None
        return results[0]

    def detect_all(self, image):
        """
        Returns ALL valid detected faces as a list of (facing, face_bbox) tuples,
        after applying the lowest-Y ceiling filter.
        Uses _last_centers to keep each detection stable across frames.
        Returns an empty list if no faces found.

        This is the method to use in main — it gives match_faces_to_tracks()
        all candidates so it can pick the one matching the target track.
        """
        if image is None or image.size == 0:
            self._last_centers = []
            return []

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        raw_faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor  = self.scale_factor,
            minNeighbors = self.min_neighbors,
            minSize      = self.min_size
        )

        if len(raw_faces) == 0:
            self._last_centers = []
            return []

        # --- Stability: sort detections by proximity to last known centers ---
        # This prevents the list order from jumping around frame to frame.
        if self._last_centers:
            assigned   = []
            unassigned = list(raw_faces)

            for last_cx, last_cy in self._last_centers:
                if not unassigned:
                    break
                best_idx = min(
                    range(len(unassigned)),
                    key=lambda i: (
                        (unassigned[i][0] + unassigned[i][2] / 2 - last_cx) ** 2 +
                        (unassigned[i][1] + unassigned[i][3] / 2 - last_cy) ** 2
                    )
                )
                assigned.append(unassigned.pop(best_idx))

            unassigned.sort(key=lambda f: f[0])
            sorted_faces = assigned + unassigned
        else:
            sorted_faces = sorted(raw_faces, key=lambda f: f[0])

        # --- Process each face and build results + centers ---
        results          = []
        new_last_centers = []

        for (x, y, fw, fh) in sorted_faces:
            result = self._process_single_face(x, y, fw, fh, image, w, h)
            if result is None:
                continue  # filtered out by aspect ratio
            results.append(result)
            new_last_centers.append((x + fw / 2, y + fh / 2))

        # --- Lowest-Y filter: discard detections significantly above the lowest face ---
        # "Lowest in frame" = highest Y value. Ceiling blobs always appear higher
        # (lower Y) than real faces, so we keep only detections within CEILING_Y_MARGIN
        # of the bottom-most face center Y.
        if len(results) > 1:
            lowest_y = max(cy for _, cy in new_last_centers)
            keep = [
                (r, c) for r, c in zip(results, new_last_centers)
                if c[1] >= lowest_y - CEILING_Y_MARGIN
            ]
            if keep:
                results, new_last_centers = zip(*keep)
                results          = list(results)
                new_last_centers = list(new_last_centers)

        self._last_centers = new_last_centers
        return results
