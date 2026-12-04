"""onboarding.py - register a new user from webcam images."""
import os
import numpy as np
import cv2
from utils import REG_DIR
from face_detection import capture_frames, detect_and_crop, draw_box, show
from face_recognition_system import get_embeddings
from database import init_db, add_user, user_exists

def register_user(name, n_images=10):
    init_db()
    name = name.strip()
    if not name:
        print("Name cannot be empty."); return False
    if user_exists(name):
        print(f"User '{name}' is already registered."); return False

    frames = capture_frames(n_images, interval=0.6)
    faces, folder = [], os.path.join(REG_DIR, name)
    os.makedirs(folder, exist_ok=True)
    for i, f in enumerate(frames):
        face, box, n_faces = detect_and_crop(f)
        if face is None:
            print(f"  frame {i + 1}: no face detected - skipped"); continue
        if n_faces > 1:
            print(f"  frame {i + 1}: {n_faces} faces, using the largest")
        faces.append(face)
        cv2.imwrite(os.path.join(folder, f"{i + 1}.png"), (face.squeeze() * 255).astype("uint8"))
    if len(faces) < 3:
        print(f"Registration failed: only {len(faces)} usable face image(s). Try again with better lighting.")
        return False
    emb = get_embeddings(np.array(faces))                       # (k, 128)
    add_user(name, emb)
    print(f"Registration successful: '{name}' stored with {len(faces)} embeddings of size {emb.shape[1]}.")
    return True
