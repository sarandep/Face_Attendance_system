# recognize_attendance.py
import os
os.environ['OPENCV_VIDEOIO_PRIORITY_MSMF'] = '0'
os.environ['QT_QPA_PLATFORM'] = 'xcb'

import cv2
import datetime
import threading
import numpy as np
import time
from app.db import faces_col, attendance_col
from utils import app
from sklearn.metrics.pairwise import cosine_similarity

def mark_attendance_async(enrollment, name):
    def insert():
        now = datetime.datetime.now()
        attendance_col.update_one(
            {"enrollment": enrollment},
            {
                "$set": {"name": name},
                "$push": {"records": {
                    "date": now.strftime("%Y-%m-%d"),
                    "time": now.strftime("%H:%M:%S"),
                    "status": "Present"
                }}
            },
            upsert=True
        )
    threading.Thread(target=insert).start()

def open_camera():
    for index in range(3):
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            print(f"[INFO] Opened camera index {index}")
            return cap
        else:
            print(f"[WARN] Camera index {index} failed")
    return None

def recognize_and_mark():
    print("[INFO] Loading known faces...")
    known_faces = list(faces_col.find())
    embeddings = [np.array(f["embedding"]).reshape(1, -1) for f in known_faces]
    enrollments = [f["enrollment"] for f in known_faces]
    names = [f["name"] for f in known_faces]

    marked_today = set()
    today = datetime.datetime.now().strftime("%Y-%m-%d")

    cap = open_camera()
    if cap is None:
        print("[ERROR] Cannot open any camera.")
        return False

    print("[INFO] Camera ready. Starting attendance. Press 'q' to quit.")
    frame_count = 0
    last_detections = []

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame_disp = cv2.resize(frame, (640, 480))
        frame_for_recognition = cv2.resize(frame, (320, 320))  # reduce recognition load
        frame_count += 1

        if frame_count % 3 == 0:  # more frequent updates
            faces = app.get(frame_for_recognition)
            new_detections = []

            scale_x = frame.shape[1] / frame_for_recognition.shape[1]
            scale_y = frame.shape[0] / frame_for_recognition.shape[0]

            for face in faces:
                x1, y1, x2, y2 = map(int, face.bbox)
                x1, y1, x2, y2 = int(x1 * scale_x), int(y1 * scale_y), int(x2 * scale_x), int(y2 * scale_y)
                emb = face.embedding

                matched = False
                for i, known_emb in enumerate(embeddings):
                    sim = cosine_similarity([emb], known_emb)[0][0]
                    if sim > 0.6:
                        enrollment = enrollments[i]
                        name = names[i]

                        if enrollment not in marked_today:
                            existing = attendance_col.find_one({
                                "enrollment": enrollment,
                                "records.date": today
                            })
                            if not existing:
                                mark_attendance_async(enrollment, name)
                                marked_today.add(enrollment)
                                print(f"[MARKED] {name} ({enrollment})")

                        new_detections.append((x1, y1, x2, y2, name))
                        matched = True
                        break

                if not matched:
                    new_detections.append((x1, y1, x2, y2, "Unknown"))

            last_detections = new_detections

        for (x1, y1, x2, y2, name) in last_detections:
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame_disp, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame_disp, name, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        try:
            cv2.imshow("Attendance", frame_disp)
        except cv2.error as e:
            print("[ERROR] Cannot show preview window:", e)
            break

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or cv2.getWindowProperty("Attendance", cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()
    return True
