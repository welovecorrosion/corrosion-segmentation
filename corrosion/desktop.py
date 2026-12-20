"""Desktop launcher: runs the Gradio app locally and shows it in a native window.

Models are downloaded from Hugging Face on first run and cached, so updating the
model on Hugging Face updates the app without a new build.
"""
import multiprocessing
import os
import socket
import sys
import time

APP_NAME = "Corrosion Segmentation"


def _fix_streams():
    # A windowed app (no console) has no stdout/stderr; logging would crash.
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w"))


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main():
    _fix_streams()
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    from corrosion.app import demo

    port = _free_port()
    demo.launch(
        server_name="127.0.0.1",
        server_port=port,
        prevent_thread_lock=True,
        ssr_mode=False,
        inbrowser=False,
    )
    url = f"http://127.0.0.1:{port}"
    try:
        import webview  # pywebview: native window

        webview.create_window(APP_NAME, url, width=1280, height=880)
        webview.start()
    except Exception:
        import webbrowser  # fallback: default browser

        webbrowser.open(url)
        while True:
            time.sleep(1)
    finally:
        demo.close()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
