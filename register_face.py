# register_face.py
import cv2
import bson
import numpy as np
import time
from app.db import faces_col
from utils import app

def open_camera():
    for index in range(3):
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            print(f"[INFO] Opened camera index {index}")
            return cap
        else:
            print(f"[WARN] Camera index {index} failed")
    return None

def register_face(enrollment, name):
    cap = open_camera()
    if not cap:
        print("[ERROR] Could not open camera.")
        return

    print("[INFO] Show your face. Press 's' to save each image, 'q' to quit.")
    img_count = 0
    max_images = 5
    image_array = []
    embedding_vector = None
    frame_count = 0
    last_faces = []

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        resized_frame = cv2.resize(frame, (640, 640))
        display_frame = resized_frame.copy()
        frame_count += 1

        if frame_count % 5 == 0:
            try:
                last_faces = app.get(resized_frame)
            except Exception as e:
                print("[ERROR] Face detection failed:", e)
                last_faces = []

        for face in last_faces:
            x1, y1, x2, y2 = map(int, face.bbox)
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        if img_count > 0:
            cv2.putText(display_frame, f"Captured: {img_count}/{max_images}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        try:
            cv2.imshow("Register Face", display_frame)
        except cv2.error as e:
            print("[ERROR] Unable to show preview:", e)
            break

        key = cv2.waitKey(1) & 0xFF

        if key == ord('s') and last_faces:
            face = last_faces[0]
            emb = face.embedding
            if embedding_vector is None:
                embedding_vector = emb.tolist()

            is_success, buffer = cv2.imencode(".jpg", frame)
            if is_success:
                image_data = buffer.tobytes()
                image_array.append({"data": bson.Binary(image_data)})
                img_count += 1
                print(f"[INFO] Saved image {img_count}/{max_images}")

            if img_count >= max_images:
                break

        elif key == ord('q'):
            break

        time.sleep(0.01)

    cap.release()
    cv2.destroyAllWindows()

    if img_count > 0 and embedding_vector:
        faces_col.insert_one({
            "name": name,
            "enrollment": enrollment,
            "images": image_array,
            "embedding": embedding_vector
        })
        print("[INFO] Registration complete.")
