"""app.py - menu-driven application (Tkinter does not run in Colab, so a text menu is used)."""
import os
from utils import MODEL_PATH
from database import init_db, list_users, delete_user
from onboarding import register_user
from face_recognition_system import run_recognition, get_threshold

MENU = """
========== FACE RECOGNITION SYSTEM ==========
 1. Home
 2. Register New User
 3. Start Face Recognition
 4. View Registered Users
 5. Delete Registered User
 6. Exit Application
"""

def home():
    print("\nSiamese Neural Network - Face Verification System")
    print("Model file :", "found" if os.path.exists(MODEL_PATH) else "NOT FOUND (train first)")
    print("Threshold  :", round(get_threshold(), 4))
    print("Users      :", len(list_users()))

def view_users():
    rows = list_users()
    if not rows: print("No registered users."); return
    print(f"{'ID':<4}{'Name':<20}{'Registered at':<22}{'Embeddings'}")
    for r in rows: print(f"{r[0]:<4}{r[1]:<20}{r[2]:<22}{r[3]}")

def main():
    init_db()
    while True:
        print(MENU)
        c = input("Enter choice (1-6): ").strip()
        if c == "1": home()
        elif c == "2": register_user(input("Enter name/ID: "))
        elif c == "3": run_recognition(num_frames=int(input("Frames to check (e.g. 3): ") or 1))
        elif c == "4": view_users()
        elif c == "5":
            n = input("Name to delete: ").strip()
            print("Deleted." if delete_user(n) else "User not found.")
        elif c == "6": print("Goodbye."); break
        else: print("Invalid choice.")

if __name__ == "__main__":
    main()
