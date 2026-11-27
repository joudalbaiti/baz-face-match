# BAZ Racing · Face Match

A computer vision kiosk app that tells visitors which famous project manager they look like. Built for **BAZ Racing** (Thamer International Schools, 2nd in Saudi Arabia) and used on an iPad at their stand during the **2026 Aramco STEM Racing World Finals in Singapore**, where the team won the Knockout Competition and Best Application of Project Management.

The theme fits the team's project-management award: the gallery is made of people known for managing projects, teams and stakeholders, from Henry Gantt to Toto Wolff, with a couple of fictional managers mixed in for fun.

## How it works

The page runs in the iPad browser and keeps the camera open. Every half second it sends a small frame to `/detect`, where a light 320 px InsightFace detector checks whether a face is in frame and close enough. After three steady frames it sends a full frame to `/match`. There, InsightFace `buffalo_l` finds the largest face and turns it into a 512-dimension normalised identity embedding. The embedding is compared with the gallery by cosine similarity (a single matrix product), and the top three matches come back with a friendly score and a one-line caption. The result stays up for a few seconds, then the app re-arms when the person steps away. There is no button to press.

Only the detection and recognition models are loaded, which roughly halves the time per scan on CPU. No photos of visitors are stored: each frame is processed in memory and discarded.

A "surprise card" (Mr. Krabs) is not matched by face. It occasionally replaces a man's top match, as a joke for the crowd.

## Try it

Live demo: the **Face match (BAZ Racing)** tab in my [AI Lab Space](https://huggingface.co/spaces/joudalbaiti/ai-lab). It runs `hf/baz_demo.py`, a Gradio version with the same model and matching, using a webcam or an uploaded photo instead of the hands-free kiosk. `space_app.py` is the same thing as a standalone app.

## Run it locally

```bash
pip install -r requirements.txt
python app.py          # kiosk version, http://localhost:8000
python space_app.py    # Gradio version (pip install gradio)
```

## Build your own gallery

Create a `people/` folder with one subfolder per person, each with one to three clear front-facing photos and an optional `caption.txt`, `name.txt` and `gender.txt`. Then run `python build_gallery.py`, which writes `static/gallery.json` (names, captions, embeddings) and the thumbnails. The source photos are not included in this repo.

## Deploy

`modal_app.py` deploys it serverless on [Modal](https://modal.com) (`modal deploy modal_app.py`), which is how it ran at the event: it scales to zero, so it costs nothing between visitors. The `Dockerfile` runs it on a Hugging Face Space or any container host on port 7860.

## Stack

Python · InsightFace (`buffalo_l`) · ONNX Runtime · OpenCV · NumPy · FastAPI · vanilla JS with the browser camera API · Modal

---

Built by [Joud Albaiti](https://joudalbaiti.github.io). The privately supplied photos of students and mentors from the event version were removed from this public copy.
