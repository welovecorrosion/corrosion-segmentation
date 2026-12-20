# Corrosion Segmentation

Detect and segment corrosion / rust on metal surfaces with YOLO11 and YOLOv8, and measure the corroded area.

- **Models:** [Decizez/yolov-corrosion-detection](https://huggingface.co/Decizez/yolov-corrosion-detection) on Hugging Face
- **Live demo:** [Hugging Face Space](https://huggingface.co/spaces/Decizez/corrosion-segmentation)

## Quick start

```bash
git clone https://github.com/welovecorrosion/corrosion-segmentation.git
cd corrosion-segmentation
pip install -r requirements.txt
python app.py
```

Open the link shown in the terminal (usually http://127.0.0.1:7860), upload a photo and pick a model. Weights download automatically from Hugging Face on first run. To use local weights instead, set `WEIGHTS_DIR=/path/to/folder`.

## Desktop app (macOS & Windows)

Runs on your own computer, with no usage limits and no Python setup.

1. Download the zip for your system from the [latest release](https://github.com/welovecorrosion/corrosion-segmentation/releases/latest).
2. Unzip and open **Corrosion Segmentation**.
3. The first start downloads the models (~65 MB) from Hugging Face; after that it works offline.

The app is not signed yet, so the first time:
- **macOS:** right-click the app → **Open** → **Open**.
- **Windows:** on the SmartScreen warning click **More info** → **Run anyway**.

To build it yourself: `pip install -r requirements.txt pywebview pyinstaller && pyinstaller desktop.spec`

## Models

| Model | Input | Mask mAP@0.5 | Mask mAP@0.5:0.95 | Notes |
| :--- | :--- | :--- | :--- | :--- |
| YOLO11-L | 1280 px | 0.560 | 0.383 | Accurate, GPU recommended |
| YOLOv8-N | 640 px | 0.434 | 0.298 | Fast, runs on CPU |

Details, classes, training settings and limitations are on the [model card](https://huggingface.co/Decizez/yolov-corrosion-detection).

## Roadmap

- [ ] Hugging Face Space demo
- [ ] Merge overlapping classes and retrain (v2)
- [ ] Rust severity level from mask area
- [ ] Batch / folder inference CLI
- [x] Desktop app for macOS and Windows

## License

AGPL-3.0, as required by the [Ultralytics license](https://ultralytics.com/license).

## Authors

- [Decizez13](https://github.com/Decizez13)
