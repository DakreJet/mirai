import numpy as np


class Track:
    def __init__(self, track_id, bbox):
        self.id = track_id
        self.bbox = bbox
        self.age = 0
        self.missed_frames = 0

    def update(self, bbox):
        self.bbox = bbox
        self.missed_frames = 0
        self.age += 1

    def mark_missed(self):
        self.missed_frames += 1
        self.age += 1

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
    
class MultiObjectTracker:
    def __init__(self, iou_threshold=0.3, max_missed=10):
        self.next_id = 0
        self.tracks = []
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed

    def update(self, detections):
        updated_tracks = []

        for track in self.tracks:
            best_iou = 0
            best_det = None

            for det in detections:
                iou = compute_iou(track.bbox, det["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_det = det

            if best_iou > self.iou_threshold:
                track.update(best_det["bbox"])
                detections.remove(best_det)
            else:
                track.mark_missed()

            updated_tracks.append(track)

        # Remove dead tracks
        self.tracks = [t for t in updated_tracks if t.missed_frames < self.max_missed]

        # Add new tracks for unmatched detections
        for det in detections:
            new_track = Track(self.next_id, det["bbox"])
            self.next_id += 1
            self.tracks.append(new_track)

        return self.tracks