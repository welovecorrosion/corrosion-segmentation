"""Model loading and analysis, shared by the web app, the desktop app and scripts."""
import os
import tempfile
from functools import lru_cache

# Spaces and packaged desktop apps cannot always write to the default config folder
os.environ.setdefault("YOLO_CONFIG_DIR", tempfile.gettempdir())

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

HF_REPO = "Decizez/yolov-corrosion-detection"

FAST, ACCURATE = "YOLOv8-N (fast)", "YOLO11-L (accurate)"
MODELS = {
    ACCURATE: ("Basic_YOLO11_v1.pt", 1280),
    FAST: ("Lite_YOLO8_v1.pt", 640),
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
CORROSION_IDS = sorted(i for i, name in CLASS_MAP.items() if name != "car")

# Auto mode: when the fast model's answer looks unsure, the accurate model takes over.
MIN_CONFIDENCE = 0.5   # best detection below this -> unsure
SMALL_SPOT = 0.01      # a rust spot under 1% of the image -> small detail
LARGE_IMAGE = 1000     # long edge in px; large photos benefit from 1280 px

# Severity classification thresholds (% of image area covered by corrosion).
# Adjust these after testing on real photos.
MILD_MAX_PCT = 5.0       # below 5% -> mild
MODERATE_MAX_PCT = 20.0  # 5% to 20% -> moderate; above 20% -> severe

SEVERITY_LABELS = {
    "mild corrosion": "mild",
    "moderate corrosion": "moderate",
    "severe corrosion": "severe",
}
SEVERITY_RANK = {"mild": 1, "moderate": 2, "severe": 3}


@lru_cache(maxsize=2)
def load_model(filename: str) -> YOLO:
    """Load weights from WEIGHTS_DIR if set, otherwise download (and cache) from Hugging Face."""
    local_dir = os.getenv("WEIGHTS_DIR")
    path = os.path.join(local_dir, filename) if local_dir else hf_hub_download(HF_REPO, filename)
    return YOLO(path)


def run(image_bgr: np.ndarray, model_name: str, conf: float):
    """Run one model on a BGR image and return the Ultralytics result."""
    filename, imgsz = MODELS[model_name]
    device = 0 if torch.cuda.is_available() else "cpu"
    result = load_model(filename)(
        image_bgr,
        imgsz=imgsz,
        conf=conf,
        # agnostic_nms: when the same rust spot is predicted as both "Rust" and
        # "rust", keep only the most confident one instead of drawing it twice.
        agnostic_nms=True,
        classes=CORROSION_IDS,  # ignore "car" so it can't hide rust
        device=device,
        verbose=False,
    )[0]
    result.names = {i: CLASS_MAP[i] for i in result.names}  # merged labels
    return result


def recommend(image_bgr: np.ndarray, fast_result):
    """Return (model to use, reason) after looking at the fast model's answer."""
    boxes = fast_result.boxes
    if fast_result.masks is None or len(boxes) == 0:
        return ACCURATE, "the fast model found nothing, so the accurate model double-checked"
    if boxes.conf.max().item() < MIN_CONFIDENCE:
        return ACCURATE, "the fast model was unsure, so the accurate model double-checked"
    smallest = (fast_result.masks.data > 0.5).flatten(1).float().mean(1).min().item()
    if smallest < SMALL_SPOT and max(image_bgr.shape[:2]) >= LARGE_IMAGE:
        return ACCURATE, "the photo is high-resolution with small rust spots"
    return FAST, "rust areas are clear, so the fast model is enough"


def classify_severity(detections: list[tuple[str, float]], corroded_area_pct: float) -> str:
    """Classify corrosion severity as none, mild, moderate, or severe.

    Prefers explicit mild/moderate/severe model labels when present (taking the
    highest level); otherwise falls back to corroded_area_pct thresholds.
    """
    if not detections and corroded_area_pct <= 0:
        return "none"

    predicted = [SEVERITY_LABELS[label] for label, _ in detections if label in SEVERITY_LABELS]
    if predicted:
        return max(predicted, key=lambda level: SEVERITY_RANK[level])

    if corroded_area_pct < MILD_MAX_PCT:
        return "mild"
    if corroded_area_pct <= MODERATE_MAX_PCT:
        return "moderate"
    return "severe"


def analyze(image_rgb: np.ndarray, model_name: str = "auto", conf: float = 0.2) -> dict:
    """Analyze an RGB image.

    model_name: "auto", FAST or ACCURATE.
    Returns a dict with: model, reason, detections [(label, confidence)],
    corroded_area_pct, severity and annotated (RGB image with masks drawn).
    """
    # Ultralytics reads numpy images as BGR (OpenCV order); without this the
    # model sees orange rust as blue and finds nothing.
    image_bgr = np.ascontiguousarray(image_rgb[:, :, ::-1])

    reason = "chosen by user"
    if model_name == "auto":
        fast_result = run(image_bgr, FAST, conf)
        model_name, reason = recommend(image_bgr, fast_result)
        result = fast_result if model_name == FAST else run(image_bgr, ACCURATE, conf)
    else:
        result = run(image_bgr, model_name, conf)

    detections, area = [], 0.0
    if result.masks is not None and len(result.boxes):
        masks = result.masks.data.cpu().numpy() > 0.5
        classes = result.boxes.cls.cpu().numpy().astype(int)
        scores = result.boxes.conf.cpu().numpy()
        area = float(masks.any(0).mean() * 100)
        detections = [(result.names[c], round(float(s), 2)) for c, s in zip(classes, scores)]

    area_pct = round(area, 1)
    return {
        "model": model_name,
        "reason": reason,
        "detections": detections,
        "corroded_area_pct": area_pct,
        "severity": classify_severity(detections, area_pct),
        "annotated": result.plot()[:, :, ::-1],  # BGR -> RGB
    }
