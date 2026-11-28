import os
import yaml
from typing import Any, Dict

DEFAULT_CONFIG: Dict[str, Any] = {
    "models": {
        "vlm": {
            "model_id": "Qwen/Qwen2.5-VL-3B-Instruct",
            "torch_dtype": "float16",
            "device_map": "auto",
            "attn_implementation": "sdpa",
            "min_pixels": 256 * 28 * 28,
            "max_pixels": 640 * 28 * 28,
            "max_side": 896,
        },
        "clip": {
            "model_id": "openai/clip-vit-base-patch32",
            "device": "cuda",
            "batch_size_images": 32,
            "batch_size_texts": 64,
        },
        "blip": {
            "model_id": "Salesforce/blip-image-captioning-base",
            "device": "cuda",
            "max_new_tokens": 30,
            "num_beams": 3,
        },
    },
    "prompts": {
        "caption": {
            "short": "Write a concise, single-sentence caption describing this image. Only mention what is clearly visible.",
            "detailed": (
                "Write a detailed paragraph describing this image, covering foreground subjects, "
                "background setting, colors, lighting, and actions. Only mention what is clearly visible."
            ),
        },
        "tokens": {"short": 60, "detailed": 200},
        "semantic": (
            "Analyze the deeper semantic meaning of this image:\n"
            "- Core Activity/Event: What is happening?\n"
            "- Entity Relationships: How do the objects or people interact?\n"
            "- Context & Mood: What is the setting, atmosphere, or implied purpose?\n"
            "- Visible Text (OCR): Transcribe any text if present."
        ),
        "schema": (
            "Analyze the image and return ONLY valid JSON, no explanation, with exactly these keys:\n"
            '{"scene_type": str, "objects": [str], "attributes": {object: [str]}, '
            '"relations": [[subject, predicate, object]], "actions": [str], "mood": str, '
            '"text_in_image": str, "keywords": [str]}\n'
            "Only include things clearly visible. Use \"\" or [] when unknown."
        ),
    },
    "search": {"default_top_k": 6, "max_top_k": 12},
    "evaluation": {
        "default_samples": 40,
        "candidate_datasets": [
            ["lmms-lab/flickr30k", "test"],
            ["nlphuji/flickr30k", "test"],
            ["jxie/flickr8k", "test"],
        ],
    },
}


def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file or return defaults."""
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            user_config = yaml.safe_load(f)
            # Shallow/deep merge with defaults
            config = DEFAULT_CONFIG.copy()
            if user_config:
                for k, v in user_config.items():
                    if isinstance(v, dict) and k in config and isinstance(config[k], dict):
                        config[k].update(v)
                    else:
                        config[k] = v
            return config
    return DEFAULT_CONFIG
