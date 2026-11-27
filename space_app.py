"""
Hugging Face Space version (Gradio). Same model and matching as app.py,
with a webcam/upload UI instead of the hands-free iPad kiosk.

Run locally:  pip install gradio  &&  python space_app.py
"""

import base64
import json
import os

import cv2
import numpy as np
import gradio as gr
from insightface.app import FaceAnalysis

try:                       # on a ZeroGPU Space; a no-op anywhere else
    import spaces
    gpu = spaces.GPU(duration=15)
except ImportError:
    def gpu(f):
        return f

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, "static")

fa = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"],
                  providers=["CPUExecutionProvider"])
fa.prepare(ctx_id=-1, det_size=(640, 640))

with open(os.path.join(STATIC, "gallery.json"), encoding="utf-8") as f:
    GALLERY = [g for g in json.load(f) if "emb" in g]
MATRIX = np.array([g["emb"] for g in GALLERY], dtype=np.float32)


def data_uri(rel):
    with open(os.path.join(STATIC, rel), "rb") as f:
        return "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()


THUMBS = {g["thumb"]: data_uri(g["thumb"]) for g in GALLERY}
with open(os.path.join(STATIC, "BLACK.png"), "rb") as f:
    LOGO = "data:image/png;base64," + base64.b64encode(f.read()).decode()


def pretty_score(cos):
    """Same mapping as the kiosk: stretch raw cosine into 45-99."""
    x = max(0.0, min(1.0, (float(cos) + 0.05) / 0.55))
    return round(45 + 54 * x, 1)


def esc(s):
    return (s or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")


def card(g, score, big=False):
    cls = "baz-card big" if big else "baz-card"
    return (f'<div class="{cls}"><img src="{THUMBS[g["thumb"]]}" alt="">'
            f'<div><div class="baz-score">{score}%</div><div class="baz-name">{esc(g["name"])}</div>'
            f'<div class="baz-cap">{esc(g.get("caption", ""))}</div></div></div>')


@gpu
def match(img):
    if img is None:
        return '<p class="baz-msg">Take a photo or upload one to see your match.</p>'
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    faces = fa.get(bgr)
    if not faces:
        return '<p class="baz-msg">No face found. Try a clear, front-facing photo.</p>'
    face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    sims = MATRIX @ np.asarray(face.normed_embedding, dtype=np.float32)
    order = np.argsort(-sims)[:3]
    first, rest = order[0], order[1:]
    html = '<div class="baz-label">You look like</div>' + card(GALLERY[first], pretty_score(sims[first]), True)
    html += '<div class="baz-label">Also close</div><div class="baz-row">'
    html += "".join(card(GALLERY[i], pretty_score(sims[i])) for i in rest) + "</div>"
    return html


CSS = """
.gradio-container{max-width:980px!important}
#baz-head{text-align:center;padding:8px 0 0}
#baz-head img{height:64px;margin:0 auto 6px}
#baz-head h1{font-size:1.9rem;margin:.2rem 0}
#baz-head p{color:#555;margin:0}
.baz-label{font-size:.8rem;letter-spacing:.12em;text-transform:uppercase;color:#2a9d96;margin:14px 0 6px;font-weight:600}
.baz-card{display:flex;gap:14px;align-items:flex-start;background:#f4fbfa;border:1px solid #d5ecea;border-radius:14px;padding:12px}
.baz-card img{width:72px;height:72px;object-fit:cover;border-radius:10px;flex:none}
.baz-card.big img{width:120px;height:120px}
.baz-card.big .baz-name{font-size:1.5rem}
.baz-score{color:#2a9d96;font-weight:700}
.baz-name{font-weight:700;font-size:1.05rem;color:#111}
.baz-cap{color:#444;font-size:.9rem;line-height:1.45;margin-top:2px}
.baz-row{display:grid;grid-template-columns:1fr 1fr;gap:10px}
@media(max-width:640px){.baz-row{grid-template-columns:1fr}}
.baz-msg{color:#555;padding:20px 0}
"""

theme = gr.themes.Soft(primary_hue="teal", neutral_hue="slate")

with gr.Blocks(title="BAZ Racing · Face Match") as demo:
    gr.HTML(f'<div id="baz-head"><img src="{LOGO}" alt="BAZ Racing"><h1>Which project manager do you look like?</h1>'
            '<p>Built for BAZ Racing at the 2026 STEM Racing World Finals in Singapore. '
            'Your photo is processed in memory and never stored.</p></div>')
    with gr.Row():
        with gr.Column(scale=5):
            cam = gr.Image(sources=["webcam", "upload"], type="numpy", label="Your photo")
            btn = gr.Button("Find my match", variant="primary")
        with gr.Column(scale=6):
            out = gr.HTML('<p class="baz-msg">Take a photo or upload one to see your match.</p>')
    gr.Markdown("InsightFace `buffalo_l` turns your face into a 512-dimension embedding, then cosine similarity "
                "ranks it against 12 people known for managing projects. "
                "[Code on GitHub](https://github.com/joudalbaiti/baz-face-match) · "
                "by [Joud Albaiti](https://joudalbaiti.github.io)")
    btn.click(match, cam, out)
    cam.change(match, cam, out)

if __name__ == "__main__":
    demo.launch(theme=theme, css=CSS)
