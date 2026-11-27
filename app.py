"""
The server. Serves the page, watches for faces, and does the matching.

Run:  python app.py      ->  http://localhost:8000
"""

import base64
import json
import random

import numpy as np
import cv2
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from insightface.app import FaceAnalysis

app = FastAPI()

print("Loading face model...")
# only the two models we use: finding the face + the 512-d identity vector.
# skipping the landmark/age models roughly halves the time per scan.
fa = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"],
                  providers=["CPUExecutionProvider"])
fa.prepare(ctx_id=-1, det_size=(640, 640))

fa_det = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"],
                      providers=["CPUExecutionProvider"])
fa_det.prepare(ctx_id=-1, det_size=(320, 320))

with open("static/gallery.json", encoding="utf-8") as f:
    ALL = json.load(f)

GALLERY = [g for g in ALL if "emb" in g]             # matched by face
SURPRISES = [g for g in ALL if g.get("surprise")]    # shown by chance, e.g. a cartoon

MATRIX = (np.array([g["emb"] for g in GALLERY], dtype=np.float32)
          if GALLERY else np.zeros((0, 512), dtype=np.float32))
print(f"Gallery loaded: {len(GALLERY)} people, {len(SURPRISES)} surprise card/s")
if not GALLERY:
    print("  !! gallery is empty - run build_gallery.py first")


def decode(data_url):
    b64 = data_url.split(",", 1)[-1]
    buf = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def biggest(faces):
    return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))


def norm_box(face, img):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in face.bbox]
    return {"x": x1 / w, "y": y1 / h, "w": (x2 - x1) / w, "h": (y2 - y1) / h}


def pretty_score(cos):
    """Stretch raw cosine (usually 0.0-0.35 between different people) into 45-99."""
    x = max(0.0, min(1.0, (cos + 0.05) / 0.55))
    return round(45 + 54 * x, 1)


class Shot(BaseModel):
    image: str


@app.post("/detect")
def detect(shot: Shot):
    img = decode(shot.image)
    if img is None:
        return {"face": False}
    faces = fa_det.get(img)
    if not faces:
        return {"face": False}
    box = norm_box(biggest(faces), img)
    return {"face": True, "box": box, "ratio": box["w"]}


@app.post("/match")
def match(shot: Shot):
    if not GALLERY:
        return {"ok": False, "error": "empty_gallery"}

    img = decode(shot.image)
    if img is None:
        return {"ok": False, "error": "bad_image"}

    faces = fa.get(img)
    if not faces:
        return {"ok": False, "error": "no_face"}

    face = biggest(faces)
    sims = MATRIX @ np.array(face.normed_embedding, dtype=np.float32)
    order = np.argsort(-sims)

    top = [{
        "name": GALLERY[i]["name"],
        "caption": GALLERY[i].get("caption", ""),
        "thumb": GALLERY[i]["thumb"],
        "score": pretty_score(float(sims[i])),
        "raw": round(float(sims[i]), 4),
    } for i in order[:3]]

    # surprise card: e.g. 1 in 10 times a man is the best match, show the cartoon instead
    best_gender = GALLERY[order[0]].get("gender", "")
    for s in SURPRISES:
        rule = s["surprise"]
        if best_gender == rule.get("when_match_is") and random.random() < rule.get("chance", 0.1):
            top = [{
                "name": s["name"],
                "caption": s.get("caption", ""),
                "thumb": s["thumb"],
                "score": round(random.uniform(88, 97), 1),   # just for fun - not a real match
                "raw": None,
                "surprise": True,
            }] + top[:2]
            break

    return {"ok": True, "top": top, "box": norm_box(face, img)}


@app.get("/")
def index():
    return FileResponse("static/index.html")


app.mount("/", StaticFiles(directory="static"), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
