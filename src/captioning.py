import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from src.models import prepare_image


def run_vlm_generation(
    vlm,
    processor,
    image: Image.Image,
    prompt: str,
    max_tokens: int = 300,
    max_side: int = 896,
) -> str:
    """Core inference engine for Qwen2.5-VL chat template."""
    processed_img = prepare_image(image, max_side=max_side)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": processed_img},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(vlm.device)

    with torch.no_grad():
        ids = vlm.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)

    trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, ids)]
    return processor.batch_decode(
        trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0].strip()


def generate_qwen_caption(
    vlm, processor, image: Image.Image, style: str = "short", config: dict = None
) -> str:
    """Generate concise or detailed captions using Qwen2.5-VL."""
    prompts = {
        "short": "Write a concise, single-sentence caption describing this image. Only mention what is clearly visible.",
        "detailed": (
            "Write a detailed paragraph describing this image, covering foreground subjects, "
            "background setting, colors, lighting, and actions. Only mention what is clearly visible."
        ),
    }
    tokens = {"short": 60, "detailed": 200}
    if config and "prompts" in config:
        prompts = config["prompts"].get("caption", prompts)
        tokens = config["prompts"].get("tokens", tokens)

    prompt = prompts.get(style, prompts["short"])
    max_tok = tokens.get(style, tokens["short"])
    return run_vlm_generation(vlm, processor, image, prompt=prompt, max_tokens=max_tok)


@torch.no_grad()
def generate_blip_caption(
    blip, blip_processor, image: Image.Image, device: str = "cuda", max_tokens: int = 30, num_beams: int = 3
) -> str:
    """Baseline image captioning using Salesforce/blip-image-captioning-base."""
    dev = device if torch.cuda.is_available() else "cpu"
    inputs = blip_processor(images=image.convert("RGB"), return_tensors="pt").to(dev)
    out = blip.generate(**inputs, max_new_tokens=max_tokens, num_beams=num_beams)
    return blip_processor.decode(out[0], skip_special_tokens=True).strip()
