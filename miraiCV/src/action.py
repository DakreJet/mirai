import math
from src.identity_utils import get_person_role


# --- Config (set by configure() from main.py) ---
_LATERAL_ANGLE_THRESHOLD = 24.0   # degrees — default, overridden by configure()
_PENDING_TIMEOUT_FRAMES  = 60     # frames  — default, overridden by configure()

# Staff roles that should be excluded from targeting
STAFF_ROLES = ("marketing", "student", "academic")


def configure(lateral_angle_threshold, pending_timeout_frames):
    """Call once from main.py after import to inject config values."""
    global _LATERAL_ANGLE_THRESHOLD, _PENDING_TIMEOUT_FRAMES
    _LATERAL_ANGLE_THRESHOLD = lateral_angle_threshold
    _PENDING_TIMEOUT_FRAMES  = pending_timeout_frames


def get_action(track, bev, frame_count):
    """
    Determines the robot's action state for a given track.

    Returns (action_str, angle_deg) where action_str is one of:
        "rotate_left <angle>"  — person too far left, robot should turn
        "rotate_right <angle>" — person too far right, robot should turn
        "approach"             — centered, confirmed visitor
        "ignore"               — centered, confirmed staff
        "pending"              — centered, recognition not complete yet

    angle_deg is the bearing from straight ahead (+ = right, - = left).
    Computed as atan2(X, Z) from BEV world coordinates.

    Pending timeout: if a centered track stays pending for more than
    PENDING_TIMEOUT_FRAMES without resolving, it's treated as "approach"
    to prevent the robot from stalling indefinitely.
    """
    u = (int(track.bbox[0]) + int(track.bbox[2])) // 2
    v = int(track.bbox[3])
    result = bev.pixel_to_ground(u, v)

    if result is None:
        return "pending", 0.0

    X, Z   = result
    angle  = math.degrees(math.atan2(X, Z))
    t_name = getattr(track, "name", "pending")
    t_role = get_person_role(t_name)

    # Out of Camera 2's FOV — rotate toward person
    if abs(angle) > _LATERAL_ANGLE_THRESHOLD:
        direction = "rotate_right" if angle > 0 else "rotate_left"
        return f"{direction} {abs(angle):.1f}", angle

    # Staff confirmed — ignore
    if getattr(track, "staff", False):
        return "ignore", angle

    # Visitor confirmed — approach
    if t_name == "unrecognized":
        return "approach", angle

    # Named non-staff — approach
    if t_name != "pending":
        return "approach", angle

    # Still pending — check timeout
    pending_since = getattr(track, "pending_centered_since", None)
    if pending_since is None:
        track.pending_centered_since = frame_count
        pending_since = frame_count

    if frame_count - pending_since >= _PENDING_TIMEOUT_FRAMES:
        return "approach", angle

    return "pending", angle


def select_target(tracks, bev):
    """
    Selects the best track to lock onto.

    Priority:
        1. Confirmed unrecognized (visitor) tracks — closest wins
        2. Pending tracks — closest wins, only if no confirmed visitor exists

    Staff tracks and tracks with no valid BEV position are excluded.

    Returns the track.id of the selected target, or None if no valid target.
    """
    best_id           = None
    best_dist         = float("inf")
    best_is_confirmed = False

    for track in tracks:
        if getattr(track, "staff", False):
            continue

        u      = (int(track.bbox[0]) + int(track.bbox[2])) // 2
        v      = int(track.bbox[3])
        result = bev.pixel_to_ground(u, v)
        if result is None:
            continue

        X, Z         = result
        dist         = math.sqrt(X**2 + Z**2)
        is_confirmed = (getattr(track, "name", "pending") == "unrecognized")

        if (is_confirmed and not best_is_confirmed) or \
           (is_confirmed == best_is_confirmed and dist < best_dist):
            best_dist         = dist
            best_id           = track.id
            best_is_confirmed = is_confirmed

    return best_id
