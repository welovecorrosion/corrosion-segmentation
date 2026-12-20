"""Corrosion segmentation demo (Gradio)."""
import os
import tempfile
from functools import lru_cache

# Spaces and packaged desktop apps cannot always write to the default config folder
os.environ.setdefault("YOLO_CONFIG_DIR", tempfile.gettempdir())

import gradio as gr
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

try:  # ZeroGPU on Hugging Face Spaces; elsewhere this is a no-op
    import spaces

    gpu = spaces.GPU(duration=30)
except ImportError:
    def gpu(fn):
        return fn

HF_REPO = "Decizez/yolov-corrosion-detection"
MODELS = {
    "YOLO11-L (accurate)": ("Basic_YOLO11_v1.pt", 1280),
    "YOLOv8-N (fast)": ("Lite_YOLO8_v1.pt", 640),
}
# The models were trained on 10 overlapping classes. We merge them into
# 5 clear output labels. Severity classes keep their level.
CLASS_MAP = {
    0: "corrosion",           # Rust
    1: "car",                 # car
    2: "corrosion",           # copper corrosion
    3: "corrosion",           # corroded-part
    4: "corrosion",           # corrosion
    5: "corrosion",           # iron rust
    6: "mild corrosion",      # mild-corrosion
    7: "moderate corrosion",  # moderate-corrosion
    8: "corrosion",           # rust
    9: "severe corrosion",    # severe-corrosion
}
CORROSION_IDS = {i for i, name in CLASS_MAP.items() if name != "car"}


@lru_cache(maxsize=2)
def load_model(filename: str) -> YOLO:
    local_dir = os.getenv("WEIGHTS_DIR")  # optional: use local weights
    path = os.path.join(local_dir, filename) if local_dir else hf_hub_download(HF_REPO, filename)
    return YOLO(path)


AUTO = "Auto (recommended)"
FAST, ACCURATE = "YOLOv8-N (fast)", "YOLO11-L (accurate)"

# When the fast model's answer looks unsure, the accurate model takes over.
MIN_CONFIDENCE = 0.5   # best detection below this -> unsure
SMALL_SPOT = 0.01      # a rust spot under 1% of the image -> small detail
LARGE_IMAGE = 1000     # long edge in px; large photos benefit from 1280 px


def run(image, model_name, conf):
    filename, imgsz = MODELS[model_name]
    device = 0 if torch.cuda.is_available() else "cpu"
    # agnostic_nms: when the same rust spot is predicted as both "Rust" and
    # "rust", keep only the most confident one instead of drawing it twice.
    result = load_model(filename)(
        image,
        imgsz=imgsz,
        conf=conf,
        agnostic_nms=True,
        classes=sorted(CORROSION_IDS),  # ignore "car" so it can't hide rust
        device=device,
        verbose=False,
    )[0]
    result.names = {i: CLASS_MAP[i] for i in result.names}  # merged labels
    return result


def recommend(image, fast_result):
    """Return (model to use, reason) after looking at the fast model's answer."""
    long_edge = max(image.shape[:2])
    boxes = fast_result.boxes
    if fast_result.masks is None or len(boxes) == 0:
        return ACCURATE, "the fast model found nothing, so the accurate model double-checked"
    if boxes.conf.max().item() < MIN_CONFIDENCE:
        return ACCURATE, "the fast model was unsure, so the accurate model double-checked"
    smallest = (fast_result.masks.data > 0.5).flatten(1).float().mean(1).min().item()
    if smallest < SMALL_SPOT and long_edge >= LARGE_IMAGE:
        return ACCURATE, "the photo is high-resolution with small rust spots"
    return FAST, "rust areas are clear, so the fast model is enough"


@gpu
def predict(image: np.ndarray, model_name: str, conf: float):
    if image is None:
        return None, "Please upload an image.", []

    # Gradio gives RGB, but Ultralytics reads numpy images as BGR (OpenCV order).
    # Without this the model sees orange rust as blue and finds nothing.
    image = np.ascontiguousarray(image[:, :, ::-1])

    reason = "chosen by you"
    if model_name == AUTO:
        fast_result = run(image, FAST, conf)
        model_name, reason = recommend(image, fast_result)
        result = fast_result if model_name == FAST else run(image, ACCURATE, conf)
    else:
        result = run(image, model_name, conf)

    annotated = result.plot()[:, :, ::-1]  # BGR -> RGB
    rows, area = [], 0.0
    if result.masks is not None:
        masks = result.masks.data.cpu().numpy() > 0.5
        classes = result.boxes.cls.cpu().numpy().astype(int)
        scores = result.boxes.conf.cpu().numpy()
        rust = masks[np.isin(classes, list(CORROSION_IDS))]
        if len(rust):
            area = rust.any(0).mean() * 100
        rows = [[result.names[c], round(float(s), 2)] for c, s in zip(classes, scores)]

    summary = (
        f"Model: {model_name} ({reason})\n"
        f"Detections: {len(rows)}  |  Corroded area: {area:.1f}% of the image"
    )
    return annotated, summary, rows


# On Spaces, download both models at startup so the GPU time is spent on
# predictions, not on downloads.
if os.getenv("SPACE_ID"):
    for _filename, _ in MODELS.values():
        load_model(_filename)

demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Image(type="numpy", label="Image"),
        gr.Dropdown([AUTO, *MODELS], value=AUTO, label="Model"),
        gr.Slider(0.05, 0.9, value=0.2, step=0.05, label="Confidence threshold"),
    ],
    outputs=[
        gr.Image(label="Result"),
        gr.Textbox(label="Summary", lines=2),
        gr.Dataframe(headers=["Class", "Confidence"], label="Detections"),
    ],
    title="Corrosion & Rust Segmentation",
    description="Upload a photo of a metal surface to segment corroded areas. "
    "Models: huggingface.co/Decizez/yolov-corrosion-detection",
)

if __name__ == "__main__":
    # SSR (server-side rendering) is not needed here and can stop on Spaces
    demo.launch(ssr_mode=False)
