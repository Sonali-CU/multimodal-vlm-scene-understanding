import torch
from typing import Optional, Tuple
from PIL import Image
from transformers import (
    AutoProcessor,
    BlipForConditionalGeneration,
    BlipProcessor,
    CLIPModel,
    CLIPProcessor,
    Qwen2_5_VLForConditionalGeneration,
)
from src.config import load_config


class ModelHub:
    """Singleton model manager that loads and caches VLM, CLIP, and BLIP models."""

    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(ModelHub, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, config_path: str = "config/config.yaml"):
        if self._initialized:
            return
        self.config = load_config(config_path)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.vlm = None
        self.vlm_processor = None
        self.clip = None
        self.clip_processor = None
        self.blip = None
        self.blip_processor = None

        self._initialized = True

    def load_vlm(self):
        """Loads Qwen2.5-VL-3B-Instruct model and processor."""
        if self.vlm is not None:
            return self.vlm, self.vlm_processor

        cfg = self.config["models"]["vlm"]
        model_id = cfg["model_id"]
        print(f"🧠 Loading {model_id} on {self.device}...")

        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=dtype,
            device_map="auto" if self.device == "cuda" else None,
            attn_implementation=cfg.get("attn_implementation", "sdpa"),
        )
        self.vlm_processor = AutoProcessor.from_pretrained(
            model_id,
            min_pixels=cfg.get("min_pixels", 256 * 28 * 28),
            max_pixels=cfg.get("max_pixels", 640 * 28 * 28),
        )
        return self.vlm, self.vlm_processor

    def load_clip(self):
        """Loads CLIP model and processor for semantic embeddings."""
        if self.clip is not None:
            return self.clip, self.clip_processor

        cfg = self.config["models"]["clip"]
        model_id = cfg["model_id"]
        print(f"🔎 Loading CLIP ({model_id})...")
        self.clip = CLIPModel.from_pretrained(model_id).to(self.device).eval()
        self.clip_processor = CLIPProcessor.from_pretrained(model_id)
        return self.clip, self.clip_processor

    def load_blip(self):
        """Loads BLIP baseline model and processor."""
        if self.blip is not None:
            return self.blip, self.blip_processor

        cfg = self.config["models"]["blip"]
        model_id = cfg["model_id"]
        print(f"📐 Loading BLIP baseline ({model_id})...")
        self.blip_processor = BlipProcessor.from_pretrained(model_id)
        self.blip = BlipForConditionalGeneration.from_pretrained(model_id).to(self.device).eval()
        return self.blip, self.blip_processor

    def load_all(self):
        """Pre-loads all models into memory."""
        self.load_vlm()
        self.load_clip()
        self.load_blip()
        print("✅ All models loaded successfully.")


def prepare_image(img: Image.Image, max_side: int = 896) -> Image.Image:
    """Normalize and resize image preserving aspect ratio."""
    img = img.convert("RGB").copy()
    img.thumbnail((max_side, max_side))
    return img
