# How close two tracks' horizontal ranges must overlap (px) to trigger the
# Y tiebreaker. If one track clearly contains the face and the other doesn't,
# the containing one wins outright.
HORIZ_TIE_TOLERANCE = 40   # pixels — tune if needed

# Padding added to each side of the body bbox's horizontal range when checking
# if a face falls within it. Accounts for imperfect horizontal alignment
# between the two cameras due to mounting offset or FOV difference.
# 0.2 = 20% of scaled body bbox width added on each side.
HORIZ_RANGE_PADDING_FRAC = 0.2

# Vertical scale: approximate mapping of Camera 1 Y to Camera 2 Y space.
# Used only for the tiebreaker; doesn't need to be pixel-perfect.
# Set by configure() from main.py using actual camera dimensions.
_SCALE_Y = 1.0


def configure(cam1_h, cam2_h, cam2_w, max_horiz_match_px=None):
    """
    Call once from main.py after import to inject camera dimension values.
    max_horiz_match_px is kept for backward compatibility but unused by the
    bbox-range matcher — padding is now proportional to body bbox width.
    """
    global _SCALE_Y
    _SCALE_Y = cam2_h / cam1_h


def match_faces_to_tracks(tracks, faces_cam2, scale_x=1.0):
    """
    Pairs each detected face from Camera 2 to the correct body track from
    Camera 1 using horizontal bbox-range overlap, with a vertical tiebreaker
    for overlapping people (tall/short standing on the same lateral line).

    Primary criterion:
        The face's horizontal center (Cam2) must fall WITHIN the body
        bbox's horizontal range (Cam1 scaled to Cam2 space, with padding).
        This scales naturally with distance — closer people have wider
        bboxes and more tolerance, distant people have narrower bboxes
        and stricter matching — unlike the old fixed MAX_HORIZ_MATCH_PX.

    Tiebreaker (activates only when 2+ tracks compete for the same face):
        When two tracks both contain the face center within their ranges
        AND their range-center distances are within HORIZ_TIE_TOLERANCE px
        of each other, prefer the track whose top-center Y (scaled to Cam2
        space) is closest to the face center Y. This handles the tall/short
        overlap case.

    Single-person scenarios are completely unaffected.

    Returns:
        dict mapping track.id -> face_roi for each successfully matched pair.
    """
    if not tracks or not faces_cam2:
        return {}

    matches      = {}
    track_ranges = []
    for track in tracks:
        x1, y1, x2, y2 = map(int, track.bbox)
        cam2_x1     = x1 * scale_x
        cam2_x2     = x2 * scale_x
        width       = cam2_x2 - cam2_x1
        padding     = width * HORIZ_RANGE_PADDING_FRAC
        cam2_top_cy = y1 * _SCALE_Y   # top-center Y scaled to Cam2 space
        track_ranges.append((track, cam2_x1 - padding, cam2_x2 + padding, cam2_top_cy))

    used_track_ids = set()
    for face_bbox, face_roi in faces_cam2:
        fx1, fy1, fx2, fy2 = face_bbox
        face_cx = (fx1 + fx2) / 2
        face_cy = (fy1 + fy2) / 2

        # Collect all tracks whose padded horizontal range contains the face center
        candidates = []
        for track, range_x1, range_x2, cam2_top_cy in track_ranges:
            if track.id in used_track_ids:
                continue
            if range_x1 <= face_cx <= range_x2:
                # Distance from range center — used to rank candidates
                range_center = (range_x1 + range_x2) / 2
                dist = abs(face_cx - range_center)
                candidates.append((track, dist, cam2_top_cy))

        if not candidates:
            continue

        if len(candidates) == 1:
            best_track = candidates[0][0]
        else:
            candidates.sort(key=lambda c: c[1])
            best_dist    = candidates[0][1]
            second_dist  = candidates[1][1]

            if second_dist - best_dist > HORIZ_TIE_TOLERANCE:
                # Clear winner — face is clearly closer to one track's center
                best_track = candidates[0][0]
            else:
                # Tie — use Y proximity as tiebreaker (tall/short overlap)
                best_track = min(
                    candidates,
                    key=lambda c: abs(face_cy - c[2])
                )[0]

        matches[best_track.id] = face_roi
        used_track_ids.add(best_track.id)

    return matches