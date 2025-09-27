import os
import cv2
import numpy as np
import datetime
from pymongo import MongoClient
from fastapi import UploadFile
from typing import List
from insightface.app import FaceAnalysis
from db import mongodb_connection
from geopy.distance import geodesic


# MongoDB connection
db = mongodb_connection()
faces_col = db["faces_api"]

# InsightFace initialization
face_app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
face_app.prepare(ctx_id=0, det_size=(640, 640))

# Define office coordinates (example)
OFFICE_LAT = 28.544270
OFFICE_LON = 77.333440
ALLOWED_DISTANCE_KM = 0.05
office_cordinates = (28.544270, 77.333440)

# --------------------- Utility Functions ---------------------

async def read_image(file: UploadFile):
    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

def normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    if norm == 0:
        return vec
    return vec / norm

def is_within_allowed_distance(lat, lon):
    try:
        office_coords = (OFFICE_LAT, OFFICE_LON)
        current_coords = (float(lat), float(lon))  # Ensure float
        distance = geodesic(office_coords, current_coords).km
        print("DIST in km", distance)
        print("App Lat: ", lat)
        print("App Lon: ", lon)
        return distance <= ALLOWED_DISTANCE_KM, distance
        # office_coords = (OFFICE_LAT, OFFICE_LON)
        # current_coords = (lat, lon)
        # distance = geodesic(office_coords, current_coords).km
        # return distance <= ALLOWED_DISTANCE_KM, distance
    except Exception as e:
        print(f"Distance check error: {e}")
        return False, None

def enhance_image(img: np.ndarray) -> np.ndarray:
    try:
        # Convert to LAB color space for CLAHE (on lightness)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)

        # Merge and convert back to BGR
        lab = cv2.merge((cl, a, b))
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        # Auto gamma correction
        gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        mean = np.mean(gray)
        gamma = 1.0 if mean == 0 else np.clip(128.0 / mean, 0.5, 2.0)
        look_up = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype("uint8")
        enhanced = cv2.LUT(enhanced, look_up)

        # Optional sharpening
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        enhanced = cv2.filter2D(enhanced, -1, kernel)

        return enhanced
    except Exception as e:
        print(f"Enhancement error: {e}")
        return img

# --------------------- Registration ---------------------

async def register_faces(enrollment: str, name: str, images: List[UploadFile]):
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

async def mark_attendance(enrollment: str, name: str, image: UploadFile, latitude: float, longitude: float, address: str):
    img = await read_image(image)
    img = enhance_image(img)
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

    # Check geolocation
    within_range, distance = is_within_allowed_distance(latitude, longitude)
    if not within_range:
        return {
            "success": False,
            "status": 403,
            "message": f"Outside allowed location. Distance from office: {distance:.2f} km",
            "data": []
        }

    now = datetime.datetime.now()
    today_str = now.strftime("%Y-%m-%d")

    attendance_entry = None
    if "attendance" in person:
        for entry in person["attendance"]:
            if entry["date"] == today_str:
                attendance_entry = entry
                break

    if attendance_entry:
        attendance_entry["status"]["punch_out"] = now.strftime("%H:%M:%S")
        attendance_entry["geo_tag"] = {
            "lat": latitude,
            "lon": longitude,
            "address": address
        }
        faces_col.update_one(
            {"enrollment": enrollment, "attendance.date": today_str},
            {"$set": {"attendance.$": attendance_entry}}
        )
        return {
            "success": True,
            "status": 200,
            "message": f"Punch-out recorded for {person['name']}",
            "data": []
        }
    else:
        faces_col.update_one(
            {"enrollment": enrollment},
            {
                "$push": {
                    "attendance": {
                        "$each": [{
                            "date": today_str,
                            "time": now.strftime("%H:%M:%S"),
                            "status": {
                                "punch_in": now.strftime("%H:%M:%S")
                            },
                            "geo_tag": {
                                "lat": latitude,
                                "lon": longitude,
                                "address": address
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
            "message": f"Punch-in recorded for {person['name']}",
            "data": []
        }
