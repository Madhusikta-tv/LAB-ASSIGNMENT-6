"""face_recognition_system.py - load model, embed faces, compare, authenticate."""
import json, os
import numpy as np
import cv2
import tensorflow as tf
from utils import (MODEL_PATH, WEIGHTS_PATH, THRESH_PATH, create_shared_network,
                   euclidean_distance, contrastive_loss, accuracy)
from face_detection import capture_frames, detect_faces, crop_face, draw_box, show
from database import get_all_users

_shared = None

def load_embedding_model():
    """Load trained Siamese model and return its shared CNN (128-d embedding extractor)."""
    global _shared
    if _shared is None:
        try:
            full = tf.keras.models.load_model(
                MODEL_PATH, safe_mode=False, compile=False,
                custom_objects={"euclidean_distance": euclidean_distance,
                                "contrastive_loss": contrastive_loss, "accuracy": accuracy})
            _shared = full.get_layer("shared_cnn")
        except Exception as e:                      # fallback: rebuild + load saved weights
            print("Full-model load failed, using saved weights instead:", type(e).__name__)
            _shared = create_shared_network(); _shared.load_weights(WEIGHTS_PATH)
    return _shared

def get_embeddings(faces):
    """faces: array (k,112,92,1) -> (k,128)."""
    return load_embedding_model().predict(np.asarray(faces), verbose=0)

def get_threshold(default=0.5):
    if os.path.exists(THRESH_PATH):
        return json.load(open(THRESH_PATH))["threshold"]
    return default

def verify(embedding, users, threshold):
    """Compare one embedding with every registered user (mean of the 3 closest references).
    Returns (name or None, best_distance, {name: distance})."""
    scores = {}
    for name, E in users:
        d = np.sort(np.linalg.norm(E - embedding, axis=1))
        scores[name] = float(d[:3].mean())
    if not scores:
        return None, float("inf"), scores
    best = min(scores, key=scores.get)
    return (best if scores[best] < threshold else None), scores[best], scores

def run_recognition(num_frames=1, threshold=None):
    """Capture frames from the webcam and authenticate every face found."""
    users = get_all_users()
    if not users:
        print("No registered users. Register someone first."); return
    thr = get_threshold() if threshold is None else threshold
    print(f"Decision threshold T = {thr:.4f}")
    for frame in capture_frames(num_frames, interval=1.0):
        boxes = detect_faces(frame)
        if not boxes:
            print("No face detected in frame - please face the camera."); show(frame); continue
        if len(boxes) > 1:
            print(f"{len(boxes)} faces detected - authenticating each one.")
        for b in boxes:
            emb = get_embeddings([crop_face(frame, b)])[0]
            name, dist, scores = verify(emb, users, thr)
            print("Distances:", {k: round(v, 3) for k, v in scores.items()})
            if name:
                print(f"AUTHENTICATED: {name} (distance {dist:.3f} < {thr:.3f})")
                draw_box(frame, b, f"{name} d={dist:.2f}", (0, 255, 0))
            else:
                print(f"UNKNOWN USER (closest distance {dist:.3f} >= {thr:.3f})")
                draw_box(frame, b, f"Unknown d={dist:.2f}", (0, 0, 255))
        show(frame)
