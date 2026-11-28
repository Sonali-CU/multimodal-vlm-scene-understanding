from PIL import Image
from src.captioning import run_vlm_generation


def answer_visual_question(
    vlm, processor, image: Image.Image, question: str, max_tokens: int = 250
) -> str:
    """Answers arbitrary natural language questions about the provided image."""
    if image is None:
        return "Please upload an image first."
    if not question or not question.strip():
        return "Please enter a question about the image."

    return run_vlm_generation(vlm, processor, image, prompt=question.strip(), max_tokens=max_tokens)
