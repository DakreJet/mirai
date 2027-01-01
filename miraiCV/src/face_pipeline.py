# How close two tracks' horizontal distances must be (px) to trigger the
# Y tiebreaker. If one track is clearly closer horizontally it wins outright.
HORIZ_TIE_TOLERANCE = 40   # pixels — tune if needed

# Horizontal matching threshold — max pixel distance between face center (Cam2)
# and body center (Cam1 scaled to Cam2 space) for a valid match.
MAX_HORIZ_MATCH_PX = 150   # pixels — tune via horizontal_match_calibration.py

# Vertical scale: approximate mapping of Camera 1 Y to Camera 2 Y space.
# Used only for the tiebreaker; doesn't need to be pixel-perfect.
# Set by configure() from main.py using actual camera dimensions.
_SCALE_Y = 1.0


def configure(cam1_h, cam2_h, cam2_w, max_horiz_match_px=None):
    """Call once from main.py after import to inject camera dimension values."""
    global _SCALE_Y, MAX_HORIZ_MATCH_PX
    _SCALE_Y = cam2_h / cam1_h
    if max_horiz_match_px is not None:
        MAX_HORIZ_MATCH_PX = max_horiz_match_px


def match_faces_to_tracks(tracks, faces_cam2, scale_x=1.0):
    """
    Pairs each detected face from Camera 2 to the correct body track from
    Camera 1 using horizontal center matching, with a vertical tiebreaker
    for overlapping people (tall/short standing on the same lateral line).

    Primary criterion:
        Horizontal distance between face center (Cam2) and body center
        (Cam1 scaled to Cam2 space) must be <= MAX_HORIZ_MATCH_PX.

    Tiebreaker (activates only when 2+ tracks compete for the same face):
        When two tracks are within HORIZ_TIE_TOLERANCE px of each other
        horizontally, prefer the track whose top-center Y (scaled to Cam2
        space) is closest to the face center Y.

    Single-person scenarios are completely unaffected.

    Returns:
        dict mapping track.id → face_roi for each successfully matched pair.
    """
    if not tracks or not faces_cam2:
        return {}

    matches       = {}
    track_centres = []
    for track in tracks:
        x1, y1, x2, y2 = map(int, track.bbox)
        cam2_cx     = ((x1 + x2) / 2) * scale_x
        cam2_top_cy = y1 * _SCALE_Y   # top-center Y scaled to Cam2 space
        track_centres.append((track, cam2_cx, cam2_top_cy))

    used_track_ids = set()
    for face_bbox, face_roi in faces_cam2:
        fx1, fy1, fx2, fy2 = face_bbox
        face_cx = (fx1 + fx2) / 2
        face_cy = (fy1 + fy2) / 2

        # Collect all candidate tracks within horizontal threshold
        candidates = []
        for track, cam2_cx, cam2_top_cy in track_centres:
            if track.id in used_track_ids:
                continue
            horiz_dist = abs(face_cx - cam2_cx)
            if horiz_dist <= MAX_HORIZ_MATCH_PX:
                candidates.append((track, horiz_dist, cam2_top_cy))

        if not candidates:
            continue

        if len(candidates) == 1:
            best_track = candidates[0][0]
        else:
            candidates.sort(key=lambda c: c[1])
            best_horiz   = candidates[0][1]
            second_horiz = candidates[1][1]

            if second_horiz - best_horiz > HORIZ_TIE_TOLERANCE:
                # Clear horizontal winner
                best_track = candidates[0][0]
            else:
                # Tie — use Y proximity as tiebreaker
                best_track = min(
                    candidates,
                    key=lambda c: abs(face_cy - c[2])
                )[0]

        matches[best_track.id] = face_roi
        used_track_ids.add(best_track.id)

    return matches
