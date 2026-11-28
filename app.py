"""
Multimodal LLM-Based Automatic Image Captioning & Semantic Understanding
Unified Gradio Web Interface
"""

import os
import tempfile
import gradio as gr
from PIL import Image

from src.models import ModelHub
from src.captioning import generate_qwen_caption
from src.semantic_extractor import extract_deep_semantics, extract_structured_json
from src.vqa import answer_visual_question
from src.search_engine import VectorSearchEngine
from src.evaluator import BenchmarkEvaluator


# Initialize Model Hub & Engines
print("🚀 Initializing Multimodal VLM Pipeline...")
hub = ModelHub()
vlm, processor = hub.load_vlm()
clip_model, clip_processor = hub.load_clip()
blip_model, blip_processor = hub.load_blip()

search_engine = VectorSearchEngine(clip_model, clip_processor, device=hub.device)
evaluator = BenchmarkEvaluator(hub, search_engine)


# Tab 1: Analyze Handler
def analyze_image(image: Image.Image):
    if image is None:
        return "Upload an image.", "", "", {}, ""
    short = generate_qwen_caption(vlm, processor, image, style="short")
    detailed = generate_qwen_caption(vlm, processor, image, style="detailed")
    semantic = extract_deep_semantics(vlm, processor, image)
    data, ok_first, ok_final = extract_structured_json(vlm, processor, image)
    status = (
        "✅ valid JSON on first try"
        if ok_first
        else "⚠️ valid JSON after retry"
        if ok_final
        else "❌ model did not return valid JSON"
    )
    return short, detailed, semantic, data, status


def handle_vqa(image: Image.Image, question: str):
    return answer_visual_question(vlm, processor, image, question)


# Tab 2: Semantic Search Handler
def handle_build_index(files, auto_caption, progress=gr.Progress()):
    auto_fn = (lambda im: generate_qwen_caption(vlm, processor, im, style="short")) if auto_caption else None
    return search_engine.build_index(files, auto_caption_fn=auto_fn, progress_callback=progress)


def handle_search_text(query, k):
    return search_engine.search_by_text(query, top_k=k)


def handle_search_image(image, k):
    return search_engine.search_by_image(image, top_k=k)


# Tab 3: Evaluation Handler
def handle_evaluation(n_samples, progress=gr.Progress()):
    results = evaluator.run_benchmark(n_samples=int(n_samples), progress_callback=progress)

    main_df = results["metrics_df"]
    struct_df = results["struct_df"]
    samples_df = results["samples_df"]
    gallery = results["gallery"]
    ds_name = results["dataset_name"]
    n = results["total_images"]

    temp_dir = tempfile.gettempdir()
    main_csv = os.path.join(temp_dir, "caption_eval_metrics.csv")
    samples_csv = os.path.join(temp_dir, "caption_eval_samples.csv")
    main_df.to_csv(main_csv, index=False)
    samples_df.to_csv(samples_csv, index=False)

    status = (
        f"✅ Done on {n} images from `{ds_name}`. Note: the detailed prompt scores lower on "
        "n-gram metrics (BLEU/CIDEr) simply because it is longer than the reference captions; "
        "compare it with CLIPScore and Recall@K."
    )
    return main_df, struct_df, samples_df, gallery, [main_csv, samples_csv], status


# Gradio Application Layout
with gr.Blocks(title="Multimodal VLM System", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# 🖼️ Multimodal LLM-Based Automatic Image Captioning & Semantic Understanding\n"
        f"**Models:** `Qwen/Qwen2.5-VL-3B-Instruct` (captioning, semantic reasoning, structured JSON, VQA) · "
        "CLIP ViT-B/32 (semantic search, CLIPScore) · BLIP-base (baseline)"
    )

    with gr.Tab("1. Analyze"):
        with gr.Row():
            with gr.Column(scale=1):
                input_img = gr.Image(type="pil", label="Upload image")
                run_btn = gr.Button("✨ Run caption + semantic analysis", variant="primary")
                gr.Markdown("### 💬 Visual Question Answering")
                vqa_in = gr.Textbox(
                    label="Ask about the image",
                    placeholder="What is the relationship between the people or objects?",
                )
                vqa_btn = gr.Button("Ask")
                vqa_out = gr.Textbox(label="Answer", lines=4)

            with gr.Column(scale=1):
                out_short = gr.Textbox(label="1. Concise automatic caption", lines=2)
                out_detailed = gr.Textbox(label="2. Detailed scene description", lines=5)
                out_sem = gr.Textbox(label="3. Deep semantic understanding", lines=8)
                out_json = gr.JSON(label="4. Structured semantic JSON")
                out_status = gr.Markdown()

        run_btn.click(
            analyze_image, input_img, [out_short, out_detailed, out_sem, out_json, out_status]
        )
        vqa_btn.click(handle_vqa, [input_img, vqa_in], vqa_out)

    with gr.Tab("2. Semantic Search"):
        gr.Markdown(
            "Upload a collection of images, build the vector index, then search by text or by example image."
        )
        files = gr.File(file_count="multiple", file_types=["image"], label="Image collection")
        with gr.Row():
            auto_cap = gr.Checkbox(label="Also auto-caption each image (slower)", value=False)
            idx_btn = gr.Button("Build index", variant="primary")
        idx_status = gr.Markdown()
        idx_btn.click(handle_build_index, [files, auto_cap], idx_status)

        k_slider = gr.Slider(1, 12, value=6, step=1, label="Results (Top-K)")
        with gr.Row():
            q_text = gr.Textbox(label="Text query", placeholder="a blue bus driving on city street")
            q_btn = gr.Button("Search")
        gal_text = gr.Gallery(label="Text → image results", columns=3)
        q_btn.click(handle_search_text, [q_text, k_slider], gal_text)
        q_text.submit(handle_search_text, [q_text, k_slider], gal_text)

        with gr.Row():
            q_img = gr.Image(type="pil", label="Query image")
            qi_btn = gr.Button("Find similar images")
        gal_img = gr.Gallery(label="Image → image results", columns=3)
        qi_btn.click(handle_search_image, [q_img, k_slider], gal_img)

    with gr.Tab("3. Evaluation"):
        gr.Markdown(
            "Runs the full pipeline on a Flickr30k test subset and compares against BLIP. "
            "About 10-15 s per image on a T4 GPU."
        )
        n_slider = gr.Slider(10, 100, value=40, step=10, label="Number of evaluation images")
        ev_btn = gr.Button("📊 Run evaluation", variant="primary")
        ev_status = gr.Markdown()
        ev_main = gr.Dataframe(label="Captioning & semantic alignment metrics")
        ev_struct = gr.Dataframe(label="Structured semantic extraction")
        ev_gal = gr.Gallery(label="Examples (reference / Qwen / BLIP)", columns=4)
        ev_samples = gr.Dataframe(label="All generated captions")
        ev_files = gr.File(file_count="multiple", label="Download results (CSV)")

        ev_btn.click(
            handle_evaluation,
            n_slider,
            [ev_main, ev_struct, ev_samples, ev_gal, ev_files, ev_status],
        )


if __name__ == "__main__":
    demo.queue().launch(share=True, debug=True)
