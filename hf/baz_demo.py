"""
Face match tab: which famous project manager do you look like?
Built for BAZ Racing at the 2026 STEM Racing World Finals in Singapore.
Code and kiosk version: https://github.com/joudalbaiti/baz-face-match
"""
import base64
import json
import threading

import numpy as np
import requests
import gradio as gr

RAW = "https://raw.githubusercontent.com/joudalbaiti/baz-face-match/main/static/"

GALLERY = [g for g in requests.get(RAW + "gallery.json", timeout=30).json() if "emb" in g]
MATRIX = np.array([g["emb"] for g in GALLERY], dtype=np.float32)


def _uri(path, mime):
    return f"data:{mime};base64," + base64.b64encode(requests.get(RAW + path, timeout=30).content).decode()


THUMBS = {g["thumb"]: _uri(g["thumb"], "image/jpeg") for g in GALLERY}
LOGO = _uri("BLACK.png", "image/png")

_fa, _lock = None, threading.Lock()


def _model():
    # loaded on first use so the rest of the lab starts fast
    global _fa
    with _lock:
        if _fa is None:
            from insightface.app import FaceAnalysis
            _fa = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"],
                               providers=["CPUExecutionProvider"])
            _fa.prepare(ctx_id=-1, det_size=(640, 640))
    return _fa


def _score(cos):
    """Same mapping as the kiosk: stretch raw cosine into 45-99."""
    x = max(0.0, min(1.0, (float(cos) + 0.05) / 0.55))
    return round(45 + 54 * x, 1)


def _esc(s):
    return (s or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")


def _card(g, score, big=False):
    return (f'<div class="baz-card{" big" if big else ""}"><img src="{THUMBS[g["thumb"]]}" alt="">'
            f'<div><div class="baz-score">{score}%</div><div class="baz-name">{_esc(g["name"])}</div>'
            f'<div class="baz-cap">{_esc(g.get("caption", ""))}</div></div></div>')


EMPTY = '<p class="baz-msg">Take a photo or upload one to see your match.</p>'


def match(img):
    if img is None:
        return EMPTY
    import cv2
    faces = _model().get(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    if not faces:
        return '<p class="baz-msg">No face found. Try a clear, front-facing photo.</p>'
    face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    sims = MATRIX @ np.asarray(face.normed_embedding, dtype=np.float32)
    top = np.argsort(-sims)[:3]
    html = '<div class="baz-label">You look like</div>' + _card(GALLERY[top[0]], _score(sims[top[0]]), True)
    html += '<div class="baz-label">Also close</div><div class="baz-row">'
    return html + "".join(_card(GALLERY[i], _score(sims[i])) for i in top[1:]) + "</div>"


STYLE = """<style>
#baz-head{text-align:center;padding:6px 0 0}
#baz-head img{height:60px;margin:0 auto 6px;background:#fff;border-radius:10px;padding:6px 10px}
#baz-head h2{margin:.2rem 0}
#baz-head p{opacity:.75;margin:0}
.baz-label{font-size:.78rem;letter-spacing:.12em;text-transform:uppercase;color:#2a9d96;margin:14px 0 6px;font-weight:600}
.baz-card{display:flex;gap:14px;align-items:flex-start;border:1px solid rgba(42,157,150,.35);background:rgba(42,157,150,.07);border-radius:14px;padding:12px}
.baz-card img{width:72px;height:72px;object-fit:cover;border-radius:10px;flex:none}
.baz-card.big img{width:120px;height:120px}
.baz-card.big .baz-name{font-size:1.45rem}
.baz-score{color:#2a9d96;font-weight:700}
.baz-name{font-weight:700;font-size:1.05rem}
.baz-cap{opacity:.8;font-size:.9rem;line-height:1.45;margin-top:2px}
.baz-row{display:grid;grid-template-columns:1fr 1fr;gap:10px}
@media(max-width:640px){.baz-row{grid-template-columns:1fr}}
.baz-msg{opacity:.75;padding:20px 0}
</style>"""


def ui():
    gr.HTML(STYLE + f'<div id="baz-head"><img src="{LOGO}" alt="BAZ Racing">'
            '<h2>Which project manager do you look like?</h2>'
            '<p>Built for BAZ Racing at the 2026 STEM Racing World Finals in Singapore. '
            'Your photo is processed in memory and never stored.</p></div>')
    with gr.Row():
        with gr.Column(scale=5):
            cam = gr.Image(sources=["webcam", "upload"], type="numpy", label="Your photo")
            btn = gr.Button("Find my match", variant="primary")
        with gr.Column(scale=6):
            out = gr.HTML(EMPTY)
    gr.Markdown("InsightFace `buffalo_l` turns your face into a 512-dimension embedding, then cosine similarity "
                f"ranks it against {len(GALLERY)} people known for managing projects. "
                "The first match takes a little longer while the model loads. "
                "[Code on GitHub](https://github.com/joudalbaiti/baz-face-match)")
    btn.click(match, cam, out)
    cam.change(match, cam, out)
