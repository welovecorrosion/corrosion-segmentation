# PyInstaller build file. From the repo root: pyinstaller packaging/desktop.spec --noconfirm
import os
import sys
from PyInstaller.utils.hooks import collect_all

ROOT = os.path.dirname(SPECPATH)  # repo root (this file is in packaging/)
sys.path.insert(0, ROOT)

datas, binaries, hiddenimports = [], [], []
for pkg in ["corrosion", "gradio", "gradio_client", "ultralytics", "safehttpx", "groovy", "webview"]:
    try:
        d, b, h = collect_all(pkg)
    except Exception:
        continue
    datas += d
    binaries += b
    hiddenimports += h

a = Analysis(
    [os.path.join(ROOT, "corrosion", "desktop.py")],
    pathex=[ROOT],
    datas=datas,
    binaries=binaries,
    hiddenimports=hiddenimports,
    # Gradio reads its own source files at runtime
    module_collection_mode={"gradio": "py", "gradio_client": "py"},
    excludes=["tensorboard", "tensorflow", "IPython", "jupyter"],
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Corrosion Segmentation",
    console=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="Corrosion Segmentation")

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="Corrosion Segmentation.app",
        bundle_identifier="com.welovecorrosion.corrosionsegmentation",
    )
