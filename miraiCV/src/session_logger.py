import sqlite3
import os
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH  = os.path.join(BASE_DIR, "database", "database.db")

# How often (in frames) to update end_time for active sessions
UPDATE_INTERVAL = 30


class SessionLogger:
    """
    Manages visit session logging in the visit_sessions table.

    Session lifecycle:
      - Session is created the FIRST TIME a face is detected for a track,
        not when the track is first created. Tracks where no face is ever
        seen are never logged.
      - A snapshot of the face is taken at that moment and stored with the session.
      - end_time is refreshed every UPDATE_INTERVAL frames (tick)
      - When a recognized identity is confirmed, the session is updated
        with the real person_id and person_name (update_identity)
      - When the track is lost, end_session does a final end_time write.

    Tracks are identified by track.id (integer assigned by MultiObjectTracker).
    """

    def __init__(self):
        os.makedirs(os.path.join(BASE_DIR, "database"), exist_ok=True)
        self.conn   = sqlite3.connect(DB_PATH, check_same_thread=False)
        self.cursor = self.conn.cursor()

        # In-memory map: track_id -> session DB row id
        self.active_sessions = {}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _now(self):
        return datetime.now().isoformat(sep=" ", timespec="seconds")

    def _get_person_id(self, name):
        """
        Look up persons.id by name (case-insensitive).
        Returns None if not found.
        """
        self.cursor.execute(
            "SELECT id FROM persons WHERE LOWER(name) = LOWER(?)",
            (name,)
        )
        row = self.cursor.fetchone()
        return row[0] if row else None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start_session(self, track_id, snapshot_path):
        """
        Called the first time a face is detected for a track.
        Creates a session with person_id=NULL, person_name="unknown_<track_id>",
        and the snapshot path of the face crop taken at that moment.
        Returns the new session DB id.
        """
        if track_id in self.active_sessions:
            return self.active_sessions[track_id]

        now         = self._now()
        person_name = f"unknown_{track_id}"
        snapshot    = os.path.normpath(snapshot_path)

        self.cursor.execute("""
            INSERT INTO visit_sessions
                (person_id, person_name, start_time, end_time, confidence, snapshot)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (None, person_name, now, now, 0.0, snapshot))
        self.conn.commit()

        session_id = self.cursor.lastrowid
        self.active_sessions[track_id] = session_id

        print(f"[SessionLogger] New session #{session_id} → {person_name}")
        return session_id

    def update_identity(self, track_id, name, confidence):
        """
        Called when a track's identity is confirmed by majority vote.
        Updates person_id (if found in DB) and person_name.
        Does nothing if the session is already logged under this name.
        """
        session_id = self.active_sessions.get(track_id)
        if session_id is None:
            return

        # Check what name is already stored — avoid redundant writes
        self.cursor.execute(
            "SELECT person_name FROM visit_sessions WHERE id = ?",
            (session_id,)
        )
        row = self.cursor.fetchone()
        if row and row[0] == name:
            return  # already up to date

        person_id = self._get_person_id(name)

        self.cursor.execute("""
            UPDATE visit_sessions
            SET person_id   = ?,
                person_name = ?,
                confidence  = ?
            WHERE id = ?
        """, (person_id, name, confidence, session_id))
        self.conn.commit()

        print(f"[SessionLogger] Session #{session_id} identified → {name} "
              f"(person_id={person_id}, conf={confidence})")

    def tick(self, track_id, frame_count):
        """
        Call every frame per active track.
        Refreshes end_time every UPDATE_INTERVAL frames.
        """
        session_id = self.active_sessions.get(track_id)
        if session_id is None:
            return

        if frame_count % UPDATE_INTERVAL == 0:
            self.cursor.execute("""
                UPDATE visit_sessions
                SET end_time = ?
                WHERE id = ?
            """, (self._now(), session_id))
            self.conn.commit()

    def end_session(self, track_id):
        """
        Called when a track is lost (missed_frames exceeded max).
        Does a final end_time update and removes it from active sessions.
        """
        session_id = self.active_sessions.pop(track_id, None)
        if session_id is None:
            return

        self.cursor.execute("""
            UPDATE visit_sessions
            SET end_time = ?
            WHERE id = ?
        """, (self._now(), session_id))
        self.conn.commit()

        print(f"[SessionLogger] Session #{session_id} closed (track {track_id} lost)")
