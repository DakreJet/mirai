import sqlite3
import os
import cv2


# --- Config (imported from main via module-level injection or defaults) ---
# These are set by main.py after import via identity_utils.configure()
_DB_PATH           = None
_VOTE_BUFFER_SIZE  = 5
_VOTE_MAJORITY     = 3
_VOTE_MIN_CONF     = 0.6
_UNKNOWN_MAX_SAVES = 15
_UNKNOWN_INTERVAL  = 17
_UNKNOWN_MIN_CONF  = 0.3


def configure(db_path, vote_buffer_size, vote_majority, vote_min_conf,
              unknown_max_saves, unknown_interval, unknown_min_conf):
    """Call once from main.py after import to inject config values."""
    global _DB_PATH, _VOTE_BUFFER_SIZE, _VOTE_MAJORITY, _VOTE_MIN_CONF
    global _UNKNOWN_MAX_SAVES, _UNKNOWN_INTERVAL, _UNKNOWN_MIN_CONF
    _DB_PATH           = db_path
    _VOTE_BUFFER_SIZE  = vote_buffer_size
    _VOTE_MAJORITY     = vote_majority
    _VOTE_MIN_CONF     = vote_min_conf
    _UNKNOWN_MAX_SAVES = unknown_max_saves
    _UNKNOWN_INTERVAL  = unknown_interval
    _UNKNOWN_MIN_CONF  = unknown_min_conf


def get_person_role(name):
    """Look up a person's role from the database by name."""
    if name == "pending":
        return "pending"
    if name == "unrecognized":
        return "visitor"
    try:
        conn   = sqlite3.connect(_DB_PATH)
        cursor = conn.cursor()
        cursor.execute("""
            SELECT roles.name FROM persons
            JOIN roles ON persons.role_id = roles.id
            WHERE LOWER(persons.name) = LOWER(?)
        """, (name,))
        row = cursor.fetchone()
        conn.close()
        return row[0] if row else "visitor"
    except Exception:
        return "visitor"


def get_majority_vote(vote_buffer):
    """
    Returns (name, avg_confidence) if a majority vote is reached,
    or (None, 0.0) if no majority yet.
    """
    if not vote_buffer:
        return None, 0.0
    counts    = {}
    conf_sums = {}
    for name, conf in vote_buffer:
        counts[name]    = counts.get(name, 0) + 1
        conf_sums[name] = conf_sums.get(name, 0.0) + conf
    for name, count in counts.items():
        if count >= _VOTE_MAJORITY:
            avg_conf = conf_sums[name] / count
            if avg_conf >= _VOTE_MIN_CONF:
                return name, round(avg_conf, 3)
    return None, 0.0


def try_save_unknown(track, face_roi, frame_count, session_dir):
    """
    Periodically saves face ROI images of unrecognized tracks to disk.
    Throttled by UNKNOWN_INTERVAL frames and capped at UNKNOWN_MAX_SAVES per track.
    """
    if getattr(track, "name", "pending") != "unrecognized":
        return
    if face_roi is None or face_roi.size == 0:
        return
    if len(getattr(track, "vote_buffer", [])) < _VOTE_BUFFER_SIZE:
        return
    if getattr(track, "confidence", 0.0) < _UNKNOWN_MIN_CONF:
        return
    save_count = getattr(track, "unknown_save_count", 0)
    if save_count >= _UNKNOWN_MAX_SAVES:
        return
    last_save = getattr(track, "unknown_last_save_frame", -_UNKNOWN_INTERVAL)
    if frame_count - last_save < _UNKNOWN_INTERVAL:
        return
    save_dir = os.path.join(session_dir, str(track.id))
    os.makedirs(save_dir, exist_ok=True)
    filename = f"unrecognized_{track.id}_{save_count}.jpg"
    cv2.imwrite(os.path.join(save_dir, filename), face_roi)
    track.unknown_save_count      = save_count + 1
    track.unknown_last_save_frame = frame_count
    print(f"[Unrecognized] Saved {filename} ({track.unknown_save_count}/{_UNKNOWN_MAX_SAVES})")
