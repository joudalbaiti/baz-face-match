"""
Builds the match gallery from the people the client provides.

Folder layout:

people/
  Person Name/            <- folder name is the name shown on screen (Arabic is fine)
    photo.jpg             <- 1-3 clear front-facing photos, any filename
    caption.txt           <- the caption shown under the name (optional)
    name.txt              <- display name, if it differs from the folder name (optional)
    gender.txt            <- "man" or "woman" (optional, used by surprise cards)

  Surprise Name/          <- a card that is NOT matched by face (e.g. a cartoon)
    image.png
    caption.txt
    surprise.json         <- {"when_match_is": "man", "chance": 0.1}

Run:  python build_gallery.py
Output: static/gallery.json  +  static/thumbs/*.jpg
"""

import os
import json
import numpy as np
import cv2
from insightface.app import FaceAnalysis

PEOPLE_DIR = "people"
OUT_JSON = os.path.join("static", "gallery.json")
THUMB_DIR = os.path.join("static", "thumbs")
EXTS = {".jpg", ".jpeg", ".jfif", ".png", ".webp", ".bmp"}

if not os.path.isdir(PEOPLE_DIR):
    raise SystemExit(f"No '{PEOPLE_DIR}' folder found next to this script.")

os.makedirs(THUMB_DIR, exist_ok=True)
for f in os.listdir(THUMB_DIR):                      # clear old thumbnails
    try:
        os.remove(os.path.join(THUMB_DIR, f))
    except OSError:
        pass

print("Loading face model...")
fa = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"],
                  providers=["CPUExecutionProvider"])
fa.prepare(ctx_id=-1, det_size=(640, 640))


def imread_unicode(path):
    """Works with Arabic / Unicode paths on Windows, unlike cv2.imread."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    except Exception:
        return None


def imwrite_unicode(path, img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if ok:
        buf.tofile(path)


def biggest_face(img):
    faces = fa.get(img)
    if not faces:
        return None
    return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))


def face_thumb(img, face, size=384):
    x1, y1, x2, y2 = [int(v) for v in face.bbox]
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    half = int(max(x2 - x1, y2 - y1) * 0.85)          # headroom so it reads as a portrait
    h, w = img.shape[:2]
    half = min(half, cx, cy, w - cx, h - cy) or 1
    crop = img[cy - half:cy + half, cx - half:cx + half]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def top_square_thumb(img, size=384):
    """Square crop anchored to the top - keeps a cartoon's head in frame."""
    h, w = img.shape[:2]
    s = min(h, w)
    x = (w - s) // 2
    return cv2.resize(img[0:s, x:x + s], (size, size), interpolation=cv2.INTER_AREA)


def read_text(person_dir, name):
    p = os.path.join(person_dir, name)
    if not os.path.exists(p):
        return ""
    with open(p, encoding="utf-8-sig") as f:        # -sig strips Notepad's BOM
        return f.read().strip()


entries, problems = [], []

for idx, name in enumerate(sorted(os.listdir(PEOPLE_DIR))):
    person_dir = os.path.join(PEOPLE_DIR, name)
    if not os.path.isdir(person_dir):
        continue

    photos = sorted(
        os.path.join(person_dir, f) for f in os.listdir(person_dir)
        if os.path.splitext(f)[1].lower() in EXTS
    )
    if not photos:
        problems.append(f"{name}: no photo in the folder")
        continue

    caption = read_text(person_dir, "caption.txt")
    name = read_text(person_dir, "name.txt") or name   # optional display-name override
    fname = f"p{idx:03d}.jpg"                          # index-based: safe for Arabic names

    # ---- surprise card: no face matching, shown by chance ----
    surprise_path = os.path.join(person_dir, "surprise.json")
    if os.path.exists(surprise_path):
        with open(surprise_path, encoding="utf-8-sig") as f:
            rule = json.load(f)
        img = imread_unicode(photos[0])
        if img is None:
            problems.append(f"{name}: can't read {os.path.basename(photos[0])}")
            continue
        imwrite_unicode(os.path.join(THUMB_DIR, fname), top_square_thumb(img))
        entries.append({"name": name, "caption": caption, "thumb": f"thumbs/{fname}",
                        "surprise": {"when_match_is": rule.get("when_match_is", "man"),
                                     "chance": float(rule.get("chance", 0.1))}})
        print(f"  ok  {name}  (surprise card: {rule})")
        continue

    # ---- normal person: matched by face ----
    embeddings, thumb_rel = [], None
    for path in photos:
        img = imread_unicode(path)
        if img is None:
            problems.append(f"{name}: can't read {os.path.basename(path)}")
            continue
        face = biggest_face(img)
        if face is None:
            problems.append(f"{name}: no face found in {os.path.basename(path)}")
            continue
        embeddings.append(face.normed_embedding)
        if thumb_rel is None:
            imwrite_unicode(os.path.join(THUMB_DIR, fname), face_thumb(img, face))
            thumb_rel = f"thumbs/{fname}"

    if not embeddings:
        continue

    vec = np.mean(embeddings, axis=0)
    vec = vec / np.linalg.norm(vec)

    entries.append({
        "name": name,
        "caption": caption,
        "gender": read_text(person_dir, "gender.txt").lower(),
        "thumb": thumb_rel,
        "emb": [round(float(x), 5) for x in vec],
    })
    print(f"  ok  {name}  ({len(embeddings)} photo/s){'' if caption else '  - no caption.txt'}")

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(entries, f, ensure_ascii=False)

n_faces = sum(1 for e in entries if "emb" in e)
print(f"\nDone. {n_faces} people + {len(entries) - n_faces} surprise card/s written to {OUT_JSON}")
if problems:
    print(f"\n{len(problems)} thing/s to fix:")
    for p in problems:
        print("   -", p)
