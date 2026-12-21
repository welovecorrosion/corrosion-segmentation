"""Gradio web interface."""
import gradio as gr
import numpy as np

from .core import ACCURATE, FAST, analyze

try:  # ZeroGPU on Hugging Face Spaces; elsewhere this is a no-op
    import spaces

    gpu = spaces.GPU(duration=30)
except ImportError:
    def gpu(fn):
        return fn

AUTO = "Auto (recommended)"


@gpu
def predict(image: np.ndarray, model_name: str, conf: float):
    if image is None:
        return None, "Please upload an image.", []
    out = analyze(image, "auto" if model_name == AUTO else model_name, conf)
    summary = (
        f"Model: {out['model']} ({out['reason']})\n"
        f"Detections: {len(out['detections'])}  |  "
        f"Corroded area: {out['corroded_area_pct']:.1f}% of the image  |  "
        f"Severity: {out['severity']}"
    )
    return out["annotated"], summary, [list(d) for d in out["detections"]]


demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Image(type="numpy", label="Image"),
        gr.Dropdown([AUTO, FAST, ACCURATE], value=AUTO, label="Model"),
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


def main():
    # SSR (server-side rendering) is not needed here and can stop on Spaces
    demo.launch(ssr_mode=False)


if __name__ == "__main__":
    main()
