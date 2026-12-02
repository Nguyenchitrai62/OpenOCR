"""OpenOCR: Pure PyTorch OCR library (training, inference, and deployment)."""

__version__ = "0.1.0"
__all__ = ["PPOCRv5Rec", "TextRecognizer", "__version__"]


def __getattr__(name: str):
    if name == "PPOCRv5Rec":
        from openocr.models.ppocrv5_rec import PPOCRv5Rec

        return PPOCRv5Rec
    if name == "TextRecognizer":
        from openocr.recognizer import TextRecognizer

        return TextRecognizer
    raise AttributeError(f"module 'openocr' has no attribute {name!r}")
