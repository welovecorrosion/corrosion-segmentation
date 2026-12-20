"""Corrosion segmentation demo (Gradio)."""
import os
from functools import lru_cache

import gradio as gr
import numpy as np
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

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


def predict(image: np.ndarray, model_name: str, conf: float):
    if image is None:
        return None, "Please upload an image.", []
    filename, imgsz = MODELS[model_name]
    # agnostic_nms: when the same rust spot is predicted as both "Rust" and
    # "rust", keep only the most confident one instead of drawing it twice.
    result = load_model(filename)(
        image, imgsz=imgsz, conf=conf, agnostic_nms=True, verbose=False
    )[0]
    result.names = {i: CLASS_MAP[i] for i in result.names}  # merged labels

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

    summary = f"Detections: {len(rows)}  |  Corroded area: {area:.1f}% of the image"
    return annotated, summary, rows


demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Image(type="numpy", label="Image"),
        gr.Dropdown(list(MODELS), value="YOLOv8-N (fast)", label="Model"),
        gr.Slider(0.05, 0.9, value=0.25, step=0.05, label="Confidence threshold"),
    ],
    outputs=[
        gr.Image(label="Result"),
        gr.Textbox(label="Summary"),
        gr.Dataframe(headers=["Class", "Confidence"], label="Detections"),
    ],
    title="Corrosion & Rust Segmentation",
    description="Upload a photo of a metal surface to segment corroded areas. "
    "Models: huggingface.co/Decizez/yolov-corrosion-detection",
)

if __name__ == "__main__":
    demo.launch()
