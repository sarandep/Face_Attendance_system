import os
import cv2
import numpy as np
import datetime
from typing import List
from fastapi import UploadFile
from geopy.distance import geodesic
from insightface.app import FaceAnalysis
from db import mongodb_connection

# Setup DB
db = mongodb_connection()
faces_col = db["faces_api"]

# Face model init
face_app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
face_app.prepare(ctx_id=0, det_size=(640, 640))

# Constants
OFFICE_LAT = 28.543531
OFFICE_LON = 77.3291077
ALLOWED_DISTANCE_KM = 0.05
office_coords = (OFFICE_LAT, OFFICE_LON)
MATCH_THRESHOLD = 0.6  # Lower = stricter

# Ensure debug image directory exists
os.makedirs("debug_images", exist_ok=True)

# ---------- UTILS ----------

async def read_image(file: UploadFile):
    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

def normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    return vec if norm == 0 else vec / norm

def is_within_allowed_distance(lat, lon):
    try:
        current_coords = (float(lat), float(lon))
        distance = geodesic(office_coords, current_coords).km
        print("Lat: ", lat)
        print("Long: ", lon)
        print(f"[DEBUG] Distance from office: {distance:.4f} km")
        return distance <= ALLOWED_DISTANCE_KM, distance
    except Exception as e:
        print(f"[ERROR] Distance check error: {e}")
        return False, None

# def enhance_image(img: np.ndarray) -> np.ndarray:
#     try:
#         lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
#         l, a, b = cv2.split(lab)

#         clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
#         cl = clahe.apply(l)

#         lab = cv2.merge((cl, a, b))
#         enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

#         # Gamma correction
#         gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
#         mean = np.mean(gray)
#         gamma = 1.0 if mean == 0 else np.clip(128.0 / mean, 0.5, 2.0)
#         lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype("uint8")
#         enhanced = cv2.LUT(enhanced, lut)

#         # Sharpen
#         kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
#         return cv2.filter2D(enhanced, -1, kernel)
#     except Exception as e:
#         print(f"[ERROR] Image enhancement failed: {e}")
#         return img

# ---------- REGISTRATION ----------

async def register_faces(enrollment: str, name: str, images: List[UploadFile]):
    existing = faces_col.find_one({"enrollment": enrollment})
    if existing:
        return {
            "success": False,
            "status": 409,
            "message": f"Face already registered for '{existing['name']}'",
            "data": []
        }

    encodings = []
    for img_file in images:
        img = await read_image(img_file)
        #img = enhance_image(img)
        faces = face_app.get(img)

        if not faces:
            print("[WARN] No face detected in one of the registration images.")
            continue

        emb = normalize(faces[0].embedding)
        encodings.append(emb.tolist())

    if len(encodings) < 1:
        return {
            "success": False,
            "status": 400,
            "message": "No valid face found in provided images.",
            "data": []
        }

    faces_col.insert_one({
        "name": name,
        "enrollment": enrollment,
        "encodings": encodings,
        "attendance": []
    })

    return {
        "success": True,
        "status": 200,
        "message": f"Face registered successfully for {name}",
        "data": []
    }

# ---------- ATTENDANCE ----------

async def mark_attendance(enrollment: str, name: str, image: UploadFile, latitude: float, longitude: float, address: str):
    img = await read_image(image)
    #img = enhance_image(img)

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    debug_path = f"debug_images/{enrollment}_{ts}.jpg"
    cv2.imwrite(debug_path, img)
    print(f"[DEBUG] Saved debug image: {debug_path}")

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

    print(f"[DEBUG] Min face distance: {min_distance:.4f}")

    if min_distance > MATCH_THRESHOLD:
        return {
            "success": False,
            "status": 403,
            "message": f"Face did not match. Distance: {min_distance:.4f}",
            "data": []
        }

    # Location check
    within_range, distance = is_within_allowed_distance(latitude, longitude)
    if not within_range:
        return {
            "success": False,
            "status": 403,
            "message": f"Not in allowed office area. Distance: {distance:.2f} km",
            "data": []
        }

    now = datetime.datetime.now()
    today_str = now.strftime("%Y-%m-%d")

    attendance_entry = next((a for a in person.get("attendance", []) if a["date"] == today_str), None)

    if attendance_entry:
        # Punch-out
        attendance_entry["status"]["punch_out"] = now.strftime("%H:%M:%S")
        attendance_entry["geo_tag"] = {"lat": latitude, "lon": longitude, "address": address}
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
        # Punch-in
        new_entry = {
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
        }
        faces_col.update_one(
            {"enrollment": enrollment},
            {"$push": {"attendance": {"$each": [new_entry], "$position": 0}}}
        )
        return {
            "success": True,
            "status": 200,
            "message": f"Punch-in recorded for {person['name']}",
            "data": []
        }
