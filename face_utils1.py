import os
import cv2
import numpy as np
import datetime
from pymongo import MongoClient
from fastapi import UploadFile
from typing import List
from insightface.app import FaceAnalysis
from db import mongodb_connection

# MongoDB connection
db = mongodb_connection()
faces_col = db["faces_api"]

# Initialize InsightFace
face_app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
face_app.prepare(ctx_id=0, det_size=(640, 640))


# --------------------- Utility Functions ---------------------

async def read_image(file: UploadFile):
    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

def normalize(vec: np.ndarray) -> np.ndarray:
    """Normalize the embedding to unit vector (L2 norm = 1)."""
    norm = np.linalg.norm(vec)
    if norm == 0:
        return vec
    return vec / norm

# --------------------- Registration ---------------------

async def register_faces(enrollment: str, name: str, images: List[UploadFile]):
    # Check if already registered
    existing = faces_col.find_one({"enrollment": enrollment})
    if existing:
        return {
            "success": False,
            "status": 409,
            "message": f"Face already registered for '{existing['name']}' (Enrollment: {enrollment}).",
            "data": []
        }

    encodings = []

    for img_file in images:
        img = await read_image(img_file)
        faces = face_app.get(img)
        if not faces:
            continue
        emb = normalize(faces[0].embedding)
        encodings.append(emb.tolist())

    if not encodings:
        return {
            "success": False,
            "status": 400,
            "message": "No valid faces found in provided images.",
            "data": []
        }

    # Save to MongoDB
    faces_col.update_one(
        {"enrollment": enrollment},
        {
            "$set": {
                "name": name,
                "enrollment": enrollment,
                "encodings": encodings
            },
            "$setOnInsert": {
                "attendance": []
            }
        },
        upsert=True
    )

    return {
        "success": True,
        "status": 200,
        "message": f"Face data for '{name}' (Enrollment: {enrollment}) registered successfully.",
        "data": []
    }

# --------------------- Attendance ---------------------

async def mark_attendance(enrollment: str, name: str, image: UploadFile):
    img = await read_image(image)
    faces = face_app.get(img)
    if not faces:
        return {
            "success": False,
            "status": 404,
            "message": "No face detected in image.",
            "data": []
        }

    current_emb = normalize(faces[0].embedding)

    person = faces_col.find_one({"enrollment": enrollment})
    if not person or "encodings" not in person:
        return {
            "success": False,
            "status": 404,
            "message": "Person not registered.",
            "data": []
        }

    known_encodings = np.array(person["encodings"])
    distances = np.linalg.norm(known_encodings - current_emb, axis=1)
    min_distance = np.min(distances)

    if min_distance > 0.6:
        return {
            "success": False,
            "status": 403,
            "message": f"Face did not match stored data. Distance: {min_distance:.4f}",
            "data": []
        }

    now = datetime.datetime.now()
    today_str = now.strftime("%Y-%m-%d")
    current_time = now.strftime("%H:%M:%S")

    updated = False

    if "attendance" in person:
        for i, entry in enumerate(person["attendance"]):
            if entry["date"] == today_str:
                # ✅ Punch out logic — update punch_out only
                update_query = {
                    f"attendance.{i}.status.punch_out": current_time
                }
                faces_col.update_one(
                    {"enrollment": enrollment},
                    {"$set": update_query}
                )
                updated = True
                break

    if not updated:
        # ✅ First punch-in
        faces_col.update_one(
            {"enrollment": enrollment},
            {
                "$push": {
                    "attendance": {
                        "$each": [{
                            "date": today_str,
                            "time": current_time,
                            "status": {
                                "punch_in": current_time
                            }
                        }],
                        "$position": 0
                    }
                }
            }
        )
        return {
            "success": True,
            "status": 200,
            "message": f"Punch in recorded for {person['name']}",
            "data": []
        }

    return {
        "success": True,
        "status": 200,
        "message": f"Punch out updated for {person['name']} at {current_time}",
        "data": []
    }
