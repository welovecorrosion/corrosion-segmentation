"""Entry point for Hugging Face Spaces and `python app.py`."""
from corrosion.app import demo, main  # noqa: F401  (Spaces looks for `demo`)

if __name__ == "__main__":
    main()
