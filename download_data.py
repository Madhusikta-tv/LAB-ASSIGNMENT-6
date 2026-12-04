"""Download the AT&T (ORL) face database into dataset/att_faces and create the project folders.

40 subjects (s1 ... s40) x 10 grayscale images of 112 x 92 pixels.
"""
import os
import shutil

import kagglehub

BASE = os.path.dirname(os.path.abspath(__file__))

for d in ["dataset", "registered_users", "models", "test_cases"]:
    os.makedirs(os.path.join(BASE, d), exist_ok=True)

src = kagglehub.dataset_download("kasikrit/att-database-of-faces")
att_root = next(r for r, dirs, _ in os.walk(src) if "s1" in dirs and "s40" in dirs)
dst = os.path.join(BASE, "dataset", "att_faces")
shutil.copytree(att_root, dst, dirs_exist_ok=True)

people = sorted((d for d in os.listdir(dst)
                 if os.path.isdir(os.path.join(dst, d)) and d.startswith("s") and d[1:].isdigit()),
                key=lambda s: int(s[1:]))
print("Individuals:", len(people),
      "| images per individual:", {len(os.listdir(os.path.join(dst, p))) for p in people})
