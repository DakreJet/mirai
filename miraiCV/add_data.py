import numpy as np
from database.database import FaceDatabase

db = FaceDatabase()

# # ------------------------
# # Add roles
# # ------------------------

# roles = ["Marketing", "Academic", "Student", "Visitor"]

# for r in roles:
#     db.add_role(r.lower())

# print("Roles initialized.")

# ------------------------
# Add a person
# ------------------------

person_id = db.add_person(
    name="kevin hart",
    gender="M",
    role_id=4
)

print("Person created:", person_id)


# # ------------------------
# # Add photo path
# # ------------------------

# db.add_photo(
#     person_id,
#     "faces/known/jordan/jordan1.jpg"
# )

# print("Photo added")


# # ------------------------
# # Add embedding
# # ------------------------

# dummy_embedding = np.random.rand(128)

# db.add_embedding(
#     person_id,
#     dummy_embedding
# )

# print("Embedding stored")


# # ------------------------
# # Save unknown face
# # ------------------------

# unknown_embedding = np.random.rand(128)

# db.save_unknown(
#     "faces/unknown/unknown_1.jpg",
#     unknown_embedding
# )

# print("Unknown face saved")


# # ------------------------
# # Start visit session
# # ------------------------

# session_id = db.start_visit(
#     person_id,
#     confidence=0.91,
#     snapshot="snapshots/visit_test.jpg"
# )

# print("Session started:", session_id)


# # ------------------------
# # Update visit session
# # ------------------------

# db.update_visit(session_id)

# print("Session updated")