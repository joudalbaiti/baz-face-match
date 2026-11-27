from pathlib import Path
import modal

HERE = Path(__file__).parent

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("insightface==2.0", "onnxruntime==1.24.4", "opencv-python-headless", "fastapi", "numpy<3")
    .run_commands("python -c \"from insightface.app import FaceAnalysis; FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])\"")
    .add_local_file(HERE / "app.py", "/root/app.py")
    .add_local_dir(HERE / "static", "/root/static")
)

app = modal.App("baz-face-match", image=image)


@app.function(cpu=(0.5, 2.0), memory=(1024, 3072), max_containers=1, scaledown_window=300, timeout=60)
@modal.concurrent(max_inputs=8)
@modal.asgi_app()
def web():
    import os, sys
    os.chdir("/root")
    sys.path.insert(0, "/root")
    from app import app as fastapi_app
    return fastapi_app
