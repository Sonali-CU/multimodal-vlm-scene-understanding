from typing import Callable, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def _extract_tensor(x, *candidate_names):
    if isinstance(x, torch.Tensor):
        return x
    for name in candidate_names:
        val = getattr(x, name, None)
        if val is not None:
            return val
    raise TypeError(f"Unexpected tensor format: {type(x)}")


class VectorSearchEngine:
    """Manages CLIP embeddings, index construction, and multi-modal semantic retrieval."""

    def __init__(self, clip_model, clip_processor, device: str = "cuda"):
        self.clip = clip_model
        self.clip_proc = clip_processor
        self.device = device if torch.cuda.is_available() else "cpu"
        self.paths: List[str] = []
        self.feats: Optional[np.ndarray] = None
        self.captions: List[str] = []

    @torch.no_grad()
    def encode_images(self, images: List[Image.Image], batch_size: int = 32) -> np.ndarray:
        """Batch encode images into L2-normalized CLIP embedding vectors."""
        out = []
        for i in range(0, len(images), batch_size):
            batch = [im.convert("RGB") for im in images[i : i + batch_size]]
            inputs = self.clip_proc(images=batch, return_tensors="pt").to(self.device)
            f = _extract_tensor(self.clip.get_image_features(**inputs), "image_embeds", "pooler_output")
            out.append(F.normalize(f.float(), dim=-1).cpu())
        return torch.cat(out).numpy()

    @torch.no_grad()
    def encode_texts(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        """Batch encode texts into L2-normalized CLIP embedding vectors."""
        out = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            inputs = self.clip_proc(
                text=batch, return_tensors="pt", padding=True, truncation=True, max_length=77
            ).to(self.device)
            f = _extract_tensor(self.clip.get_text_features(**inputs), "text_embeds", "pooler_output")
            out.append(F.normalize(f.float(), dim=-1).cpu())
        return torch.cat(out).numpy()

    def build_index(
        self,
        image_files: List[Union[str, any]],
        auto_caption_fn: Optional[Callable[[Image.Image], str]] = None,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> str:
        """Build in-memory normalized vector index over uploaded image collection."""
        if not image_files:
            return "Upload some images first."

        paths = [f if isinstance(f, str) else getattr(f, "name", str(f)) for f in image_files]
        images = [Image.open(p).convert("RGB") for p in paths]
        feats = self.encode_images(images)

        caps = [""] * len(paths)
        if auto_caption_fn:
            for i, img in enumerate(images):
                if progress_callback:
                    progress_callback((i + 1) / len(images), desc="Auto-captioning")
                caps[i] = auto_caption_fn(img)

        self.paths = paths
        self.feats = feats
        self.captions = caps
        status = f"✅ Indexed {len(paths)} images" + (" with auto-captions." if auto_caption_fn else ".")
        return status

    def _rank(self, query_vec: np.ndarray, top_k: int) -> List[Tuple[str, str]]:
        if self.feats is None or len(self.paths) == 0:
            raise ValueError("Search index is empty. Build the index first.")
        # Cosine similarity for unit-normalized vectors
        sims = self.feats @ query_vec
        ranked_indices = np.argsort(-sims)[: int(top_k)]
        return [
            (self.paths[idx], f"{sims[idx]:.3f} {self.captions[idx]}".strip())
            for idx in ranked_indices
        ]

    def search_by_text(self, text_query: str, top_k: int = 6) -> List[Tuple[str, str]]:
        """Text-to-image semantic search."""
        if not text_query or not text_query.strip():
            return []
        q_vec = self.encode_texts([text_query.strip()])[0]
        return self._rank(q_vec, top_k)

    def search_by_image(self, query_image: Image.Image, top_k: int = 6) -> List[Tuple[str, str]]:
        """Image-to-image visual similarity search."""
        if query_image is None:
            return []
        q_vec = self.encode_images([query_image])[0]
        return self._rank(q_vec, top_k)
