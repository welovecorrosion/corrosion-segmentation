# Corrosion Segmentation

Find and measure rust and corrosion on metal surfaces from a photo. The app draws a mask over every corroded area and tells you what percentage of the image is corroded.

| | |
| :-- | :-- |
| **Live demo** | [Hugging Face Space](https://huggingface.co/spaces/Decizez/corrosion-segmentation) |
| **Desktop app** | [Latest release](https://github.com/welovecorrosion/corrosion-segmentation/releases/latest) (macOS, Windows) |
| **Models** | [Decizez/yolov-corrosion-detection](https://huggingface.co/Decizez/yolov-corrosion-detection) |

## Try it

### 1. In the browser
Open the [live demo](https://huggingface.co/spaces/Decizez/corrosion-segmentation), upload a photo and press **Submit**. Nothing to install.

### 2. Desktop app (macOS & Windows)
Runs on your own computer, with no usage limits and no Python setup.

1. Download the zip for your system from the [latest release](https://github.com/welovecorrosion/corrosion-segmentation/releases/latest).
2. Unzip and open **Corrosion Segmentation**.
3. The first start downloads the models (~65 MB); after that it works offline.

The app is not signed yet, so the first time:
- **macOS:** right-click the app → **Open** → **Open**, or **System Settings → Privacy & Security → Open Anyway**.
- **Windows:** on the SmartScreen warning click **More info** → **Run anyway**.

### 3. With Python
```bash
pip install git+[https://github.com/welovecorrosion/corrosion-segmentation](https://github.com/welovecorrosion/corrosion-segmentation)
corrosion-app
```
Then open the link shown in the terminal (usually http://127.0.0.1:7860).

Use it in your own code:
```python
from PIL import Image
import numpy as np
from corrosion.core import analyze

out = analyze(np.array(Image.open("photo.jpg").convert("RGB")))
print(out["model"], out["corroded_area_pct"], out["detections"])
```

### 4. Batch prediction (CLI)
After cloning the repository, you can run `predict.py` on a folder of images and export results to a CSV file:

```bash
python predict.py --input photos/ --model lite --conf 0.25 --out results.csv --save-images output/
```

| Option | Description |
| :-- | :-- |
| `--input` | Folder containing input images (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`, `.tif`, `.tiff`) |
| `--model` | Model choice: `lite`, `basic`, or `auto` (default: `auto`) |
| `--conf` | Confidence threshold (default: `0.2`) |
| `--out` | Output CSV path (default: `results.csv`) |
| `--save-images` | Optional folder to save annotated images with masks drawn |

The exported CSV includes these columns: `filename`, `model`, `detections`, `corroded_area_pct`, and `severity`.

## How it works

- **Two models.** YOLO11-L (accurate, 1280 px) and YOLOv8-N (fast, 640 px), both instance segmentation models.
- **Auto mode.** The fast model looks first. If it finds nothing, is unsure (best confidence under 0.5), or the photo is large with very small rust spots, the accurate model double-checks. The summary says which model was used and why.
- **Merged classes.** The models were trained on 10 overlapping labels (`Rust`, `rust`, `iron rust`, ...). The app merges them into `corrosion`, `mild corrosion`, `moderate corrosion` and `severe corrosion`.
- **Corroded area.** The share of image pixels covered by corrosion masks.

| Model | Input | Mask mAP@0.5 | Mask mAP@0.5:0.95 |
| :--- | :--- | :--- | :--- |
| YOLO11-L | 1280 px | 0.560 | 0.383 |
| YOLOv8-N | 640 px | 0.434 | 0.298 |

Training details, classes and limitations are on the [model card](https://huggingface.co/Decizez/yolov-corrosion-detection).

## Project structure

```
corrosion/
  core.py       model loading and analysis (used by everything else)
  app.py        Gradio web interface
  desktop.py    desktop launcher (native window)
packaging/
  desktop.spec  PyInstaller build file for the desktop app
.github/workflows/
  build.yml     builds the macOS and Windows apps on every release
app.py          entry point for Hugging Face Spaces and `python app.py`
predict.py      batch / folder inference CLI script
pyproject.toml  package settings (pip install)
```

## Development

```bash
git clone [https://github.com/welovecorrosion/corrosion-segmentation.git](https://github.com/welovecorrosion/corrosion-segmentation.git)
cd corrosion-segmentation
pip install -e ".[desktop]"

python app.py                 # web interface
python -m corrosion.desktop   # desktop window
```

Set `WEIGHTS_DIR=/path/to/folder` to use local `.pt` files instead of downloading them.

**Build the desktop app yourself:** `pyinstaller packaging/desktop.spec --noconfirm` (output in `dist/`).
**Release:** publishing a release with a tag like `v1.1` builds both desktop apps and attaches them to it.

## Contributing

Found a wrong result? Open an [issue](https://github.com/welovecorrosion/corrosion-segmentation/issues) with the photo and the model you used.

To change code, work on a branch and open a pull request.

## Roadmap

- [x] Web demo with automatic model choice
- [x] Desktop app for macOS and Windows
- [x] pip package
- [ ] Batch / folder inference with CSV output
- [ ] Rust severity level from mask area
- [ ] Model v2: merged classes, separate test set

## License

AGPL-3.0, as required by the [Ultralytics license](https://ultralytics.com/license).

## Authors

- [Decizez13](https://github.com/Decizez13)
- [Efe Akten](https://github.com/Efeaktensuitup)