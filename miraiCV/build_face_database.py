"""
build_face_database.py
----------------------
Syncs the faces/known/ folder with the database, then generates face encodings
and saves them to a pickle file.

Folder structure expected:
    faces/known/
        john/
            john_0.jpg
        jane/
            jane_0.jpg

What this script does:
    1. For each person folder, looks up the person in the DB by name (lowercase match)
    2. If person doesn't exist in DB, warns and skips 
       use face_register_calibrated.py to register new people first
    3. Syncs image files in the folder to the photos table (no duplicates)
    4. Regenerates embeddings for that person and saves to:
         - database (embeddings table)
         - encodings/encodings.pickle

NOTE: Enrollment photos are 300x300 resized face crops.
      upsample=1 is used so dlib reliably finds faces at that size.

NOTE: This script never deletes or modifies any person's name, gender, or role.

Run from project root:
    python build_face_database.py
"""

import os
import pickle
import cv2
import face_recognition
from database.database import FaceDatabase

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

KNOWN_FACES_DIR = os.path.join(BASE_DIR, "faces", "known")
ENCODINGS_DIR   = os.path.join(BASE_DIR, "encodings")
ENCODINGS_PATH  = os.path.join(ENCODINGS_DIR, "encodings.pickle")

SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png")


def get_existing_photo_paths(db, person_id):
    """Return a set of normalized paths already in the photos table for this person."""
    db.cursor.execute(
        "SELECT file_path FROM photos WHERE person_id = ?",
        (person_id,)
    )
    return {os.path.normpath(row[0]) for row in db.cursor.fetchall()}


def sync_photos(db, person_id, person_folder):
    """
    Ensures every image file in the folder is linked to the person in the DB.
    Skips files already registered (checked by normalized path).
    Returns a list of all valid image paths in the folder.
    """
    existing_paths = get_existing_photo_paths(db, person_id)
    all_paths = []

    for fname in sorted(os.listdir(person_folder)):
        if not fname.lower().endswith(SUPPORTED_EXTENSIONS):
            continue

        full_path = os.path.normpath(os.path.join(person_folder, fname))
        all_paths.append(full_path)

        if full_path not in existing_paths:
            db.add_photo(person_id, full_path)
            print(f"  [+] Linked new photo: {fname}")
        else:
            print(f"  [=] Already linked:   {fname}")

    return all_paths


def process_dataset():
    os.makedirs(ENCODINGS_DIR, exist_ok=True)

    db = FaceDatabase()
    db.create_tables()

    if not os.path.exists(KNOWN_FACES_DIR):
        print(f"[Error] Folder '{KNOWN_FACES_DIR}' not found.")
        return

    person_folders = [
        f for f in sorted(os.listdir(KNOWN_FACES_DIR))
        if os.path.isdir(os.path.join(KNOWN_FACES_DIR, f))
    ]

    if not person_folders:
        print("No person folders found. Nothing to process.")
        return

    all_encodings = []
    all_names     = []

    print("=" * 50)
    print("Building face database...\n")

    for folder_name in person_folders:
        person_folder = os.path.join(KNOWN_FACES_DIR, folder_name)

        db.cursor.execute(
            "SELECT id, name, gender FROM persons WHERE LOWER(REPLACE(name, ' ', '_')) = LOWER(?)",
            (folder_name,)
        )
        row = db.cursor.fetchone()

        if row is None:
            print(f"[!] '{folder_name}' not found in database.")
            print(f"    Run face_register_calibrated.py to register this person first.")
            print(f"    Skipping.\n")
            continue

        person_id, db_name, gender = row
        print(f"Processing: '{db_name}' (id={person_id}, gender={gender})")

        image_paths = sync_photos(db, person_id, person_folder)

        if not image_paths:
            print(f"  [!] No images found in folder. Skipping.\n")
            continue

        # Clear old embeddings and regenerate fresh
        db.cursor.execute(
            "DELETE FROM embeddings WHERE person_id = ?",
            (person_id,)
        )
        db.conn.commit()

        person_encoding_count = 0

        for path in image_paths:
            fname = os.path.basename(path)

            image_bgr = cv2.imread(path)

            if image_bgr is None:
                print(f"  [!] Could not load {fname}, skipping.")
                continue

            image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

            if image.dtype.name != "uint8" or len(image.shape) != 3 or image.shape[2] != 3:
                print(f"  [!] {fname} could not be converted to RGB uint8, skipping.")
                continue

            print(f"  [debug] shape={image.shape}, dtype={image.dtype}")

            # upsample=1 ensures dlib finds faces in 300x300 enrollment crops
            locations = face_recognition.face_locations(
                image,
                number_of_times_to_upsample=2,
                model="hog"
            )

            if not locations:
                print(f"  [!] No face detected in {fname}, skipping.")
                continue

            encodings = face_recognition.face_encodings(image, locations, model='large')
            # encodings = face_recognition.face_encodings(image, locations)

            if not encodings:
                print(f"  [!] Encoding failed for {fname}, skipping.")
                continue

            db.add_embedding(person_id, encodings[0])

            all_encodings.append(encodings[0])
            all_names.append(db_name.lower())

            person_encoding_count += 1
            print(f"  [ok] {fname}")

        print(f"  ? {person_encoding_count} encoding(s) generated for '{db_name}'\n")

    if not all_encodings:
        print("[!] No encodings generated. Check your images.")
        return

    data = {"encodings": all_encodings, "names": all_names}
    with open(ENCODINGS_PATH, "wb") as f:
        pickle.dump(data, f)

    print("=" * 50)
    print(f"Done!")
    print(f"  Total encodings : {len(all_encodings)}")
    print(f"  Unique persons  : {len(set(all_names))}")
    print(f"  Pickle saved to : {ENCODINGS_PATH}")


if __name__ == "__main__":
    process_dataset()
