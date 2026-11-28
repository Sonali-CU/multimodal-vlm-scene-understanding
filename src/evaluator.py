import json
import os
import re
import tempfile
from typing import Any, Callable, Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
from PIL import Image

from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.rouge.rouge import Rouge

from src.models import prepare_image


def normalize_caption(text: str) -> str:
    """Lowercases and cleans punctuation for n-gram metric alignment."""
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text.lower()).split())


def compute_coco_metrics(
    references: List[List[str]], candidates: List[str]
) -> Dict[str, float]:
    """Computes BLEU-4, ROUGE-L, and CIDEr using official COCO evaluation tools."""
    gts = {i: [normalize_caption(r) for r in references[i]] for i in range(len(candidates))}
    res = {i: [normalize_caption(c) or "empty"] for i, c in enumerate(candidates)}

    bleu_score, _ = Bleu(4).compute_score(gts, res, verbose=0)
    rouge_score, _ = Rouge().compute_score(gts, res)
    cider_score, _ = Cider().compute_score(gts, res)

    return {
        "BLEU-4": float(bleu_score[3]),
        "ROUGE-L": float(rouge_score),
        "CIDEr": float(cider_score),
    }


def compute_clip_metrics(
    candidate_captions: List[str],
    img_feats: np.ndarray,
    search_engine,
) -> Dict[str, float]:
    """Computes CLIPScore and Cross-Modal Recall@1, Recall@5, Recall@10."""
    text_feats = search_engine.encode_texts(candidate_captions)
    sims = text_feats @ img_feats.T  # Cosine similarities matrix [N, N]

    # Standard CLIPScore scaling: 2.5 * max(cos_sim, 0)
    diag_sims = np.diag(sims)
    clipscore = float(np.mean(2.5 * np.clip(diag_sims, 0, None)))

    # Ranking matrix
    ranks = (-sims).argsort(axis=1)
    pos = np.array([np.where(ranks[i] == i)[0][0] for i in range(len(candidate_captions))])

    out = {"CLIPScore": round(clipscore, 4)}
    for k in (1, 5, 10):
        out[f"Recall@{k}"] = round(float((pos < k).mean()), 4)
    return out


class BenchmarkEvaluator:
    """Automated benchmark loader and evaluation suite on Flickr30k / Flickr8k."""

    def __init__(self, model_hub, search_engine):
        self.hub = model_hub
        self.search_engine = search_engine
        self.cached_images: List[Image.Image] = []
        self.cached_references: List[List[str]] = []
        self.cached_dataset_name: str = ""

    def load_dataset(self, n_samples: int = 40) -> Tuple[List[Image.Image], List[List[str]], str]:
        """Loads streaming samples from Hugging Face dataset."""
        from datasets import load_dataset

        if len(self.cached_images) >= n_samples:
            return (
                self.cached_images[:n_samples],
                self.cached_references[:n_samples],
                self.cached_dataset_name,
            )

        candidate_datasets = [
            ("lmms-lab/flickr30k", "test"),
            ("nlphuji/flickr30k", "test"),
            ("jxie/flickr8k", "test"),
        ]
        errors = []

        for name, split in candidate_datasets:
            try:
                ds = load_dataset(name, split=split, streaming=True)
                images, refs = [], []
                for row in ds:
                    if "caption" in row:
                        c = row["caption"]
                        r = [c] if isinstance(c, str) else list(c)
                    else:
                        r = [row[k] for k in sorted(k for k in row if k.startswith("caption"))]
                    if not r:
                        continue
                    images.append(prepare_image(row["image"], 768))
                    refs.append(r)
                    if len(images) >= n_samples:
                        break

                if len(images) >= min(n_samples, 10):
                    self.cached_images = images
                    self.cached_references = refs
                    self.cached_dataset_name = name
                    return images, refs, name
            except Exception as e:
                errors.append(f"{name}: {str(e)[:100]}")

        raise RuntimeError("Failed to load evaluation datasets: " + " | ".join(errors))

    def run_benchmark(
        self,
        n_samples: int = 40,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> Dict[str, Any]:
        """Runs complete evaluation against Qwen2.5-VL (short/detailed) and BLIP baseline."""
        from src.captioning import generate_blip_caption, generate_qwen_caption
        from src.semantic_extractor import extract_structured_json

        vlm, proc = self.hub.load_vlm()
        blip, blip_proc = self.hub.load_blip()

        images, refs, dataset_name = self.load_dataset(n_samples)
        total = len(images)

        short_caps, detailed_caps, blip_caps = [], [], []
        ok_first, ok_final = 0, 0
        obj_counts, rel_counts = [], []
        structured_samples = []

        for i, img in enumerate(images):
            if progress_callback:
                progress_callback(i / total, desc=f"Evaluating image {i + 1}/{total}")

            short_caps.append(generate_qwen_caption(vlm, proc, img, style="short"))
            detailed_caps.append(generate_qwen_caption(vlm, proc, img, style="detailed"))
            blip_caps.append(generate_blip_caption(blip, blip_proc, img))

            d, f1, f2 = extract_structured_json(vlm, proc, img)
            ok_first += int(f1)
            ok_final += int(f2)
            if f2:
                obj_counts.append(len(d.get("objects", [])))
                rel_counts.append(
                    len(d.get("relations", [])) if isinstance(d.get("relations"), list) else 0
                )
            structured_samples.append(json.dumps(d)[:300])

        if progress_callback:
            progress_callback(0.95, desc="Computing semantic & lexical metrics...")

        img_feats = self.search_engine.encode_images(images)

        rows = []
        for name, caps in [
            ("Qwen2.5-VL (short prompt)", short_caps),
            ("Qwen2.5-VL (detailed prompt)", detailed_caps),
            ("BLIP-base (baseline)", blip_caps),
        ]:
            m = compute_coco_metrics(refs, caps)
            m.update(compute_clip_metrics(caps, img_feats, self.search_engine))
            m["Avg words"] = round(float(np.mean([len(c.split()) for c in caps])), 3)
            rows.append({"System": name, **m})

        human_metrics = compute_clip_metrics([r[0] for r in refs], img_feats, self.search_engine)
        rows.append(
            {
                "System": "Human reference #1 (ceiling)",
                "BLEU-4": None,
                "ROUGE-L": None,
                "CIDEr": None,
                **human_metrics,
                "Avg words": round(float(np.mean([len(r[0].split()) for r in refs])), 3),
            }
        )

        metrics_df = pd.DataFrame(rows)
        struct_df = pd.DataFrame(
            [
                {
                    "Images": total,
                    "Valid JSON (first try)": round(ok_first / total, 3),
                    "Valid JSON (after 1 retry)": round(ok_final / total, 3),
                    "Avg objects / image": round(float(np.mean(obj_counts)), 2) if obj_counts else 0,
                    "Avg relations / image": round(float(np.mean(rel_counts)), 2) if rel_counts else 0,
                }
            ]
        )

        samples_df = pd.DataFrame(
            {
                "Reference": [r[0] for r in refs],
                "Qwen short": short_caps,
                "Qwen detailed": detailed_caps,
                "BLIP": blip_caps,
                "Qwen JSON (truncated)": structured_samples,
            }
        )

        gallery = [
            (images[i], f"REF: {refs[i][0]}\nQWEN: {short_caps[i]}\nBLIP: {blip_caps[i]}")
            for i in range(min(8, total))
        ]

        return {
            "metrics_df": metrics_df,
            "struct_df": struct_df,
            "samples_df": samples_df,
            "gallery": gallery,
            "dataset_name": dataset_name,
            "total_images": total,
        }
