"""
Standalone CLI Benchmark Evaluation Script
Evaluates Qwen2.5-VL and BLIP-base baseline on Flickr30k or Flickr8k.
"""

import argparse
import os
import pandas as pd
from src.models import ModelHub
from src.search_engine import VectorSearchEngine
from src.evaluator import BenchmarkEvaluator


def main():
    parser = argparse.ArgumentParser(description="Evaluate Multimodal VLM on Flickr30k benchmark")
    parser.add_argument("--samples", type=int, default=40, help="Number of benchmark images to evaluate")
    parser.add_argument("--output_dir", type=str, default="data", help="Directory to save metric CSV files")
    parser.add_argument("--device", type=str, default="cuda", help="Target computing device")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"🚀 Starting Benchmark Evaluation on {args.samples} images...")
    hub = ModelHub()
    clip_model, clip_proc = hub.load_clip()
    search_engine = VectorSearchEngine(clip_model, clip_proc, device=args.device)
    evaluator = BenchmarkEvaluator(hub, search_engine)

    def progress(pct, desc=""):
        print(f"[{pct*100:5.1f}%] {desc}")

    results = evaluator.run_benchmark(n_samples=args.samples, progress_callback=progress)

    metrics_df = results["metrics_df"]
    struct_df = results["struct_df"]
    samples_df = results["samples_df"]

    print("\n" + "=" * 80)
    print("📊 CAPTIONING & SEMANTIC ALIGNMENT METRICS")
    print("=" * 80)
    print(metrics_df.to_string(index=False))

    print("\n" + "=" * 80)
    print("📐 STRUCTURED SEMANTIC EXTRACTION")
    print("=" * 80)
    print(struct_df.to_string(index=False))

    metrics_path = os.path.join(args.output_dir, "caption_eval_metrics.csv")
    samples_path = os.path.join(args.output_dir, "caption_eval_samples.csv")
    struct_path = os.path.join(args.output_dir, "caption_eval_structured.csv")

    metrics_df.to_csv(metrics_path, index=False)
    samples_df.to_csv(samples_path, index=False)
    struct_df.to_csv(struct_path, index=False)

    print(f"\n✅ Results successfully exported to:\n  - {metrics_path}\n  - {samples_path}\n  - {struct_path}")


if __name__ == "__main__":
    main()
