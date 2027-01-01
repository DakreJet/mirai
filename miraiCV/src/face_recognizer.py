import os
import pickle
import cv2
import numpy as np
import face_recognition

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENCODINGS_PATH = os.path.join(BASE_DIR, "encodings", "encodings.pickle")


class FaceRecognizer:
    def __init__(self, encodings_path=ENCODINGS_PATH, tolerance=0.5):
        """
        tolerance: lower = stricter matching (0.4-0.6 is typical)
        """
        self.tolerance = tolerance
        self.known_encodings = []
        self.known_names = []
        self.load_encodings(encodings_path)

    def load_encodings(self, path):
        """Load known face encodings from pickle file."""
        if not os.path.exists(path):
            print(f"[FaceRecognizer] Warning: encodings file not found at '{path}'.")
            print(f"[FaceRecognizer] Run build_face_database.py first.")
            return

        with open(path, "rb") as f:
            data = pickle.loads(f.read())

        self.known_encodings = data["encodings"]
        self.known_names = data["names"]
        print(f"[FaceRecognizer] Loaded {len(self.known_names)} encoding(s) "
              f"for: {set(self.known_names)}")

    def recognize(self, face_image):
        """
        Given a cropped face image (BGR numpy array), returns (name, confidence).
        confidence is 1 - face_distance (higher = more confident match).
        Returns ("unknown", 0.0) if no match or no face detected.
        """
        if face_image is None or face_image.size == 0:
            return "unknown", 0.0

        if not self.known_encodings:
            return "unknown", 0.0

        # Use cv2.cvtColor for consistent BGR->RGB conversion (avoids dlib issues)
        rgb = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)

        locations = face_recognition.face_locations(rgb)

        if not locations:
            return "unknown", 0.0

        encodings = face_recognition.face_encodings(rgb, locations, model='large')

        if not encodings:
            return "unknown", 0.0

        encoding = encodings[0]

        distances = face_recognition.face_distance(self.known_encodings, encoding)
        best_idx = int(np.argmin(distances))
        best_distance = distances[best_idx]
        confidence = round(1.0 - float(best_distance), 3)

        if best_distance > self.tolerance:
            return "unknown", confidence

        return self.known_names[best_idx], confidence
