#!/usr/bin/env python3
"""
Jarvis Vision - Face recognition for profile switching.
Subcommands:
  add <name>   - Capture face samples and train model for <name>
  watch        - Run continuous recognition, optionally send to Jarvis API
  list         - List known faces
  delete <name> - Delete face model for <name>
"""
import sys
import os
import cv2
import numpy as np
import time
import argparse
import subprocess
import json
import tempfile
import shlex

# Optional: MySQL connection
try:
    import pymysql
    HAVE_MYSQL = True
except Exception:
    pymysql = None
    HAVE_MYSQL = False

# Configuration
CASCADE_PATH = os.path.expanduser('~/.hermes/haarcascade_frontalface_default.xml')
DB_HOST = '192.168.55.41'
DB_PORT = 3306
DB_USER = 'root'
DB_PASS = os.environ.get('JARVIS_DB_PASS', 'change-me')
DB_NAME = 'jarvis'
TABLE_NAME = 'face_model'  # columns: id INT AUTO_INCREMENT PRIMARY KEY, name VARCHAR(255) UNIQUE, model BLOB
FACE_SIZE = (100, 100)  # resize faces to this size for training
MAX_SAMPLES = 20  # number of face samples to collect per person
CAM_INDEX = 0  # default webcam

def ensure_cascade():
    if not os.path.exists(CASCADE_PATH):
        print(f"ERROR: Cascade file not found at {CASCADE_PATH}")
        print("Please ensure opencv-contrib-python is installed and the cascade file exists.")
        sys.exit(1)
    return cv2.CascadeClassifier(CASCADE_PATH)

def get_db_connection():
    if not HAVE_MYSQL:
        print("ERROR: pymysql not installed. Install with: pip install pymysql")
        sys.exit(1)
    return pymysql.connect(host=DB_HOST, port=DB_PORT, user=DB_USER, password=DB_PASS, database=DB_NAME, autocommit=True)

def init_db():
    conn = get_db_connection()
    with conn.cursor() as cursor:
        cursor.execute(f"""CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
            id INT AUTO_INCREMENT PRIMARY KEY,
            name VARCHAR(255) UNIQUE NOT NULL,
            model LONGBLOB NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        ) ENGINE=InnoDB""")
        cursor.execute(f"ALTER TABLE {TABLE_NAME} MODIFY model LONGBLOB NOT NULL")
    conn.close()

def model_to_blob(model):
    """Serialize OpenCV LBPH model to bytes."""
    with tempfile.NamedTemporaryFile(suffix='.yml', delete=False) as f:
        model.save(f.name)
        with open(f.name, 'rb') as fp:
            data = fp.read()
        os.unlink(f.name)
    return data

def blob_to_model(blob):
    """Deserialize bytes to OpenCV LBPH model."""
    with tempfile.NamedTemporaryFile(suffix='.yml', delete=False) as f:
        f.write(blob)
        f.flush()
        model = cv2.face.LBPHFaceRecognizer_create()
        model.read(f.name)
        os.unlink(f.name)
    return model

def fetch_model(name):
    conn = get_db_connection()
    with conn.cursor() as cursor:
        cursor.execute(f"SELECT model FROM {TABLE_NAME} WHERE name=%s", (name,))
        row = cursor.fetchone()
    conn.close()
    if row:
        return blob_to_model(row[0])
    return None

def save_model(name, model):
    blob = model_to_blob(model)
    conn = get_db_connection()
    with conn.cursor() as cursor:
        cursor.execute(f"""
            INSERT INTO {TABLE_NAME} (name, model) VALUES (%s, %s)
            ON DUPLICATE KEY UPDATE model=%s
        """, (name, blob, blob))
    conn.close()

def delete_model(name):
    conn = get_db_connection()
    with conn.cursor() as cursor:
        cursor.execute(f"DELETE FROM {TABLE_NAME} WHERE name=%s", (name,))
    conn.close()

def list_models():
    conn = get_db_connection()
    with conn.cursor() as cursor:
        cursor.execute(f"SELECT name FROM {TABLE_NAME} ORDER BY name")
        rows = cursor.fetchall()
    conn.close()
    return [r[0] for r in rows]

def detect_faces(gray, cascade):
    return cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30), flags=cv2.CASCADE_SCALE_IMAGE)

def capture_samples(name):
    print(f"[INFO] Starting face capture for '{name}'. Look at the camera.")
    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam")
        return None
    cascade = ensure_cascade()
    faces = []
    while len(faces) < MAX_SAMPLES:
        ret, frame = cap.read()
        if not ret:
            print("[WARNING] Empty frame")
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects = detect_faces(gray, cascade)
        if len(rects) > 0:
            # Take the largest face
            (x, y, w, h) = max(rects, key=lambda r: r[2] * r[3])
            face_img = gray[y:y+h, x:x+w]
            face_img = cv2.resize(face_img, FACE_SIZE)
            faces.append(face_img)
            # Draw rectangle
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, f"Samples: {len(faces)}/{MAX_SAMPLES}", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        # Show preview
        cv2.imshow('Face Capture - Press q to cancel', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("[INFO] Cancelled by user")
            cap.release()
            cv2.destroyAllWindows()
            return None
    cap.release()
    cv2.destroyAllWindows()
    if len(faces) == 0:
        print("[ERROR] No faces captured")
        return None
    print(f"[INFO] Captured {len(faces)} face samples")
    return faces

def train_recognizer(face_samples, labels):
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(face_samples, np.array(labels))
    return recognizer

def add_name(name):
    print(f"[INFO] Adding face model for '{name}'")
    faces = capture_samples(name)
    if faces is None:
        return False
    labels = [0] * len(faces)  # single label per name
    recognizer = train_recognizer(faces, labels)
    save_model(name, recognizer)
    print(f"[SUCCESS] Saved model for '{name}'")
    return True

def recognize_loop(api_url=None):
    print("[INFO] Loading known faces...")
    known_names = list_models()
    if not known_names:
        print("[WARNING] No known faces found. Please run 'add' first.")
        return
    models = {}
    for name in known_names:
        model = fetch_model(name)
        if model is None:
            print(f"[WARNING] Could not load model for {name}")
        else:
            models[name] = model
    if not models:
        print("[ERROR] No usable models")
        return
    # We'll use a simple approach: predict with each model and choose the one with lowest confidence
    # (lower confidence = better match in LBPH)
    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam")
        return
    cascade = ensure_cascade()
    print("[INFO] Starting recognition. Press q to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects = detect_faces(gray, cascade)
        for (x, y, w, h) in rects:
            face_img = gray[y:y+h, x:x+w]
            face_img = cv2.resize(face_img, FACE_SIZE)
            best_name = "Unknown"
            best_conf = 9999  # LBPH: lower is better
            for name, model in models.items():
                try:
                    label, conf = model.predict(face_img)
                    if conf < best_conf:
                        best_conf = conf
                        best_name = name
                except Exception as e:
                    # print(f"[DEBUG] Prediction error for {name}: {e}")
                    pass
            # Draw box
            color = (0, 255, 0) if best_name != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, f"{best_name} ({int(best_conf)})", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            # If API provided and known, send a POST (simple)
            if api_url and best_name != "Unknown":
                try:
                    import requests
                    payload = {"name": best_name, "confidence": float(best_conf)}
                    requests.post(api_url, json=payload, timeout=2)
                except Exception:
                    pass
        cv2.imshow('Face Recognition - Press q to quit', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Stopped recognition")

def list_names():
    names = list_models()
    if names:
        print("Known faces:")
        for n in names:
            print(f"  - {n}")
    else:
        print("No known faces.")

def delete_name(name):
    if name in list_models():
        delete_model(name)
        print(f"[INFO] Deleted model for '{name}'")
    else:
        print(f"[WARNING] '{name}' not found")

def main():
    parser = argparse.ArgumentParser(description='Jarvis Vision - Face recognition')
    subparsers = parser.add_subparsers(dest='command', required=True)

    # add
    p_add = subparsers.add_parser('add', help='Add a new face model')
    p_add.add_argument('name', help='Name of the person')

    # watch
    p_watch = subparsers.add_parser('watch', help='Run continuous recognition')
    p_watch.add_argument('--api', help='Optional URL to POST recognition results to')

    # list
    subparsers.add_parser('list', help='List known faces')

    # delete
    p_del = subparsers.add_parser('delete', help='Delete a face model')
    p_del.add_argument('name', help='Name to delete')

    args = parser.parse_args()

    init_db()
    if args.command == 'add':
        success = add_name(args.name)
        sys.exit(0 if success else 1)
    elif args.command == 'watch':
        recognize_loop(args.api)
    elif args.command == 'list':
        list_names()
    elif args.command == 'delete':
        delete_name(args.name)

if __name__ == '__main__':
    main()