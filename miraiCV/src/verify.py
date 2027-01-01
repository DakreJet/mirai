import math

STAFF_ROLES = ("marketing", "student", "academic")

FACE_STAFF_CONF = 0.55
LANYARD_MIN_CONF = 0.50
LANYARD_VOTES = 5
LANYARD_MAJORITY = 3

FOOT_EDGE_PX = 8
FACE_WIDTH_M = 0.15
FACE_PADDING_PX = 30
PERSON_HEIGHT_M = 1.65
PERSON_WIDTH_M = 0.45
EDGE_CHECK_PX = 8


def configure(face_staff_conf=None, lanyard_min_conf=None, lanyard_votes=None, lanyard_majority=None):
    global FACE_STAFF_CONF, LANYARD_MIN_CONF, LANYARD_VOTES, LANYARD_MAJORITY
    if face_staff_conf is not None:
        FACE_STAFF_CONF = face_staff_conf
    if lanyard_min_conf is not None:
        LANYARD_MIN_CONF = lanyard_min_conf
    if lanyard_votes is not None:
        LANYARD_VOTES = lanyard_votes
    if lanyard_majority is not None:
        LANYARD_MAJORITY = lanyard_majority


def torso_crop_cam2(frame2, face_bbox):
    h, w = frame2.shape[:2]
    fx1, fy1, fx2, fy2 = face_bbox
    fw, fh = fx2 - fx1, fy2 - fy1
    x1 = max(0, int(fx1 - fw))
    x2 = min(w, int(fx2 + fw))
    y1 = max(0, int(fy1 + fh * 0.5))
    y2 = min(h, int(fy2 + fh * 3.5))
    return frame2[y1:y2, x1:x2]


def torso_crop_cam1(frame1, bbox):
    h, w = frame1.shape[:2]
    x1, y1, x2, y2 = map(int, bbox)
    bh = y2 - y1
    return frame1[max(0, y1 + int(bh * 0.12)):min(h, y1 + int(bh * 0.6)), max(0, x1):min(w, x2)]


def add_lanyard_vote(track, conf):
    buf = getattr(track, "lanyard_buffer", [])
    buf.append(conf)
    if len(buf) > LANYARD_VOTES:
        buf.pop(0)
    track.lanyard_buffer = buf


def lanyard_state(track):
    buf = getattr(track, "lanyard_buffer", [])
    hits = [c for c in buf if c >= LANYARD_MIN_CONF]
    conf = round(max(buf), 3) if buf else 0.0
    return len(hits) >= LANYARD_MAJORITY, len(buf) >= LANYARD_VOTES, conf


def face_state(track, role, pending_timeout_frames, frame_count):
    name = getattr(track, "name", "pending")
    conf = float(getattr(track, "confidence", 0.0) or 0.0)
    staff = name not in ("pending", "unrecognized") and role in STAFF_ROLES and conf >= FACE_STAFF_CONF
    since = getattr(track, "pending_centered_since", None)
    timed_out = since is not None and frame_count - since >= pending_timeout_frames
    checked = name != "pending" or timed_out
    return staff, checked, round(conf, 3)


def visible(valid, x, y):
    if valid is None:
        return True
    h, w = valid.shape
    xi, yi = int(round(x)), int(round(y))
    return 0 <= xi < w and 0 <= yi < h and bool(valid[yi, xi])


def camera_distance(track, bev, cam1_h, face_bbox=None, cam2_fx=None, cam1_fy=None, valid=None):
    x1, y1, x2, y2 = map(float, track.bbox)
    u = (x1 + x2) / 2
    mid = (y1 + y2) / 2
    e = EDGE_CHECK_PX
    feet_seen = y2 < cam1_h - FOOT_EDGE_PX and all(visible(valid, x, y2 + e) for x in (u - e, u, u + e))
    head_seen = y1 > FOOT_EDGE_PX and visible(valid, u, y1 - e)
    sides_seen = visible(valid, x1 - e, mid) and visible(valid, x2 + e, mid)
    if feet_seen:
        ground = bev.pixel_to_ground(u, y2)
        if ground is not None:
            return ground[0], ground[1], "feet"
    z = None
    source = None
    if face_bbox is not None and cam2_fx:
        face_w = (face_bbox[2] - face_bbox[0]) - 2 * FACE_PADDING_PX
        if face_w > 10:
            z, source = cam2_fx * FACE_WIDTH_M / face_w, "face"
    if z is None and sides_seen and x2 - x1 > 15:
        z, source = bev.fx * PERSON_WIDTH_M / (x2 - x1), "width"
    if z is None and cam1_fy and head_seen and feet_seen and y2 - y1 > 20:
        z, source = cam1_fy * PERSON_HEIGHT_M / (y2 - y1), "height"
    if z is None:
        return None, None, None
    x = z * (u - bev.cx) / bev.fx
    return x, z, source


def verdict(face_staff, face_checked, lanyard, lanyard_checked):
    if face_staff or lanyard:
        return "staff"
    if face_checked and lanyard_checked:
        return "visitor"
    return "pending"


def bearing_deg(x, z):
    return math.degrees(math.atan2(x, z))
