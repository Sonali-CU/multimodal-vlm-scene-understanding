import json
import re
from typing import Any, Dict, Tuple
from PIL import Image
from src.captioning import run_vlm_generation


DEFAULT_SEMANTIC_PROMPT = (
    "Analyze the deeper semantic meaning of this image:\n"
    "- Core Activity/Event: What is happening?\n"
    "- Entity Relationships: How do the objects or people interact?\n"
    "- Context & Mood: What is the setting, atmosphere, or implied purpose?\n"
    "- Visible Text (OCR): Transcribe any text if present."
)

DEFAULT_SCHEMA_PROMPT = (
    "Analyze the image and return ONLY valid JSON, no explanation, with exactly these keys:\n"
    '{"scene_type": str, "objects": [str], "attributes": {object: [str]}, '
    '"relations": [[subject, predicate, object]], "actions": [str], "mood": str, '
    '"text_in_image": str, "keywords": [str]}\n'
    "Only include things clearly visible. Use \"\" or [] when unknown."
)


def extract_deep_semantics(vlm, processor, image: Image.Image, prompt: str = None) -> str:
    """Extract multi-layered semantic understanding (Activity, Relationships, Mood, OCR)."""
    p = prompt or DEFAULT_SEMANTIC_PROMPT
    return run_vlm_generation(vlm, processor, image, prompt=p, max_tokens=300)


def sanitize_and_parse_json(raw_text: str) -> Dict[str, Any] | None:
    """Strip markdown backticks, isolate JSON payload, and parse safely."""
    cleaned = re.sub(r"```(?:json)?", "", raw_text).strip()
    match = re.search(r"\{.*\}", cleaned, re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        if isinstance(data, dict) and isinstance(data.get("objects"), list):
            return data
    except (json.JSONDecodeError, ValueError):
        pass
    return None


def extract_structured_json(
    vlm, processor, image: Image.Image, prompt: str = None
) -> Tuple[Dict[str, Any], bool, bool]:
    """
    Extract structured knowledge graph in JSON with 1 automatic retry on validation failure.
    Returns:
        (data_dict, valid_on_first_try, valid_on_final_try)
    """
    p = prompt or DEFAULT_SCHEMA_PROMPT
    raw_1 = run_vlm_generation(vlm, processor, image, prompt=p, max_tokens=400)
    parsed_1 = sanitize_and_parse_json(raw_1)
    if parsed_1 is not None:
        return parsed_1, True, True

    # Retry once
    raw_2 = run_vlm_generation(vlm, processor, image, prompt=p, max_tokens=400)
    parsed_2 = sanitize_and_parse_json(raw_2)
    if parsed_2 is not None:
        return parsed_2, False, True

    return {"error": "invalid JSON", "raw_output": raw_2[:400]}, False, False
