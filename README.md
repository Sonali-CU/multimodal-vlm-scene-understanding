# 🖼️ Multimodal LLM-Based Automatic Image Captioning & Semantic Understanding

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hugging Face Transformers](https://img.shields.io/badge/%F0%9F%A4%97-Transformers%204.49%2B-yellow.svg)](https://huggingface.co/docs/transformers)
[![Gradio UI](https://img.shields.io/badge/Gradio-4.20%2B-orange.svg?logo=gradio&logoColor=white)](https://gradio.app/)
[![Models](https://img.shields.io/badge/Backbone-Qwen2.5--VL--3B%20%7C%20CLIP--ViT--B%2F32%20%7C%20BLIP--base-brightgreen.svg)](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)
[![License: MIT](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

An end-to-end, multi-stage deep learning framework for **multi-granular image captioning**, **deep semantic scene graph extraction**, **visual question answering (VQA)**, and **vector-based cross-modal semantic search**. The system integrates **Qwen2.5-VL-3B-Instruct** for dense autoregressive visual reasoning, **CLIP ViT-B/32** for dual-encoder metric-space embedding and zero-shot retrieval, and **BLIP-base** as an empirical benchmark baseline.

---

## 📑 Table of Contents
- [System Architecture](#-system-architecture)
- [Key Features](#-key-features)
  - [Tab 1: Scene Analysis & VQA](#1-analyze-scene-analysis--visual-question-answering)
  - [Tab 2: Multimodal Semantic Search](#2-semantic-search-vector-retrieval-engine)
  - [Tab 3: Quantitative Benchmarking](#3-evaluation-quantitative-benchmarks--error-analysis)
- [Benchmark Results & Comparative Analysis](#-benchmark-results--comparative-analysis)
- [Structured Semantic JSON Extraction](#-structured-semantic-json-extraction)
- [Project Directory Structure](#-project-directory-structure)
- [Installation & Quickstart](#-installation--quickstart)
- [Usage Guide](#-usage-guide)
  - [1. Launching Gradio Web App](#1-launching-the-interactive-web-application)
  - [2. CLI Automated Benchmarking](#2-running-automated-evaluation-via-cli)
- [Colab Notebook](#-interactive-google-colab-notebook)
- [Citation](#-citation)

---

## 🏛️ System Architecture

The pipeline processes input visual stimuli through two complementary pathways:
1. **Generative Autoregressive Reasoning Pathway (Qwen2.5-VL-3B-Instruct)**: Transforms raw pixels into dynamic visual tokens via native dynamic resolution patchification (`min_pixels=256*28*28`, `max_pixels=640*28*28`), followed by Scaled Dot-Product Attention (`sdpa`) language modeling to synthesize concise captions, multi-facet scene descriptions, OCR transcriptions, and schema-constrained JSON scene graphs.
2. **Dense Contrastive Metric Pathway (CLIP ViT-B/32)**: Projects image patches and textual tokens into a shared $512$-dimensional hypersphere with $L_2$ normalization, powering real-time text-to-image and image-to-image semantic vector search as well as reference-free CLIPScore evaluations.

```mermaid
flowchart TD
    subgraph Input_Stage ["Input Stage"]
        IMG["Input Image / Gallery"]
        TXT_Q["Text Query / Question"]
    end

    subgraph Preprocessing ["Preprocessing & Vision Encoding"]
        PREP["Dynamic Resizer & Thumbnailer (max_side=896)"]
        DYN_PATCH["Qwen2.5 Dynamic Vision Encoder<br/>(min: 200K px, max: 501K px)"]
        CLIP_VISION["CLIP ViT-B/32 Visual Encoder<br/>(Patch 32x32, 512-d)"]
        CLIP_TEXT["CLIP ViT-B/32 Text Encoder<br/>(Masked Self-Attention, 512-d)"]
    end

    subgraph Reasoning_Core ["Multimodal LLM Reasoning Core (Qwen2.5-VL-3B)"]
        CHAT_TMPL["Chat Template & Prompt Conditioning"]
        LLM_DECODER["Transformer Decoder (FP16 / SDPA)"]
        VQA_ENGINE["Visual Question Answering (VQA)"]
        SCHEMA_VERIFIER["JSON Schema Validator & Auto-Retry Fallback"]
    end

    subgraph Dense_Retrieval ["Metric Search Engine"]
        L2_NORM["L2 Vector Normalization"]
        VEC_INDEX["In-Memory Normalized Embeddings Index"]
        COS_RANK["Cosine Similarity Matrix Multiplier & Top-K Ranker"]
    end

    subgraph Outputs ["Task Deliverables"]
        CAP_OUT["1. Concise Caption (60 tok)<br/>2. Detailed Paragraph (200 tok)"]
        SEM_OUT["3. Deep Semantics & OCR<br/>4. Scene Graph JSON"]
        VQA_OUT["VQA Contextual Answers"]
        RET_OUT["Ranked Image Gallery with Cosine Scores"]
        EVAL_OUT["COCO Metrics (BLEU/ROUGE/CIDEr)<br/>CLIPScore & Recall@K"]
    end

    IMG --> PREP
    PREP --> DYN_PATCH
    PREP --> CLIP_VISION
    TXT_Q --> CHAT_TMPL
    TXT_Q --> CLIP_TEXT

    DYN_PATCH --> CHAT_TMPL
    CHAT_TMPL --> LLM_DECODER

    LLM_DECODER --> CAP_OUT
    LLM_DECODER --> SEM_OUT
    LLM_DECODER --> SCHEMA_VERIFIER
    LLM_DECODER --> VQA_ENGINE
    VQA_ENGINE --> VQA_OUT

    CLIP_VISION --> L2_NORM
    CLIP_TEXT --> L2_NORM
    L2_NORM --> VEC_INDEX
    VEC_INDEX --> COS_RANK
    COS_RANK --> RET_OUT

    CAP_OUT --> EVAL_OUT
    CLIP_VISION --> EVAL_OUT
```

---

## 🌟 Key Features

The application is organized into three specialized functional tabs designed for interactive exploration, retrieval, and empirical validation:

### 1. Analyze: Scene Analysis & Visual Question Answering
- **Dual-Granularity Captioning**:
  - *Concise Automatic Caption*: Instantaneous 1-sentence synopsis strictly grounded in visible evidence.
  - *Detailed Scene Description*: Multi-sentence narrative detailing foreground subjects, background architectural context, atmospheric lighting, and action dynamics.
- **Deep Semantic Understanding**: Systematic multi-facet decomposition:
  - *Core Activity / Event*: High-level event categorization.
  - *Entity Relationships*: Relational links between persons, equipment, and environment.
  - *Context & Mood*: Setting, emotional tone, and implied purpose.
  - *Visible Text (OCR)*: Accurate recognition and transcription of background signs, posters, and book covers.
- **Structured Knowledge Graph Extraction**: Rigid JSON schema enforcement (`scene_type`, `objects`, `attributes`, `relations` [subject-predicate-object triplets], `actions`, `mood`, `text_in_image`, `keywords`) backed by an automated retry fallback handler.
- **Visual Question Answering (VQA)**: Free-form conversational reasoning capable of resolving subtle visual attributes, counting, spatial relations, and deductive age/identity cues.

![Tab 1: Scene Analysis](assets/screenshots/tab1_scene_analysis.png)
*Figure 1: Deep scene analysis of an elderly patron at an outdoor cafe reading "The Daily Times" newspaper, with OCR transcription, extracted entities, and mood categorization.*

![Tab 1: Visual Question Answering](assets/screenshots/tab1_vqa_reasoning.png)
*Figure 2: Visual Question Answering demonstrating multi-modal deductive reasoning (estimating age bracket based on beard, glasses, posture, and clothing).*

---

### 2. Semantic Search: Vector Retrieval Engine
- **Zero-Shot Dense Retrieval**: Encodes uploaded gallery images into unit-normalized 512-d CLIP embedding vectors.
- **Text-to-Image Querying**: Natural language conceptual queries (e.g., `"Bus/Car Vehicles"`, `"people eating street food"`) projected into embedding space, ranking gallery images via cosine similarity.
- **Image-to-Image Visual Similarity**: Reverse image search matching complex semantic motifs (e.g., identifying Victoria Memorial in Kolkata from alternate photographic angles or distinguishing Indian curry variants).
- **Auto-Caption Integration**: Optional pipeline that pre-computes Qwen2.5-VL concise captions to display along with retrieval confidence scores.

![Tab 2: Text-to-Image Search](assets/screenshots/tab2_text_search_multi.png)
*Figure 3: Semantic text query `"Bus/Car Vehicles"` retrieving top ranked matches: a modern blue city bus (score: 0.257) and a bustling Indian street with a yellow Ambassador taxi and auto-rickshaw (score: 0.226).*

![Tab 2: Image-to-Image Similarity](assets/screenshots/tab2_image_search_curry.png)
*Figure 4: Reverse visual similarity search for Indian cuisine, accurately ranking identical creamy chicken curry (score: 1.000) and structurally similar paneer/tofu curry (score: 0.874).*

---

### 3. Evaluation: Quantitative Benchmarks & Error Analysis
- **Benchmark Loader**: Directly streams unseen test subsets from **Flickr30k** (`lmms-lab/flickr30k`) and **Flickr8k**.
- **Comprehensive Metric Suite**:
  - *Lexical n-gram overlap*: **BLEU-4**, **ROUGE-L**, and **CIDEr** (via `pycocoevalcap`).
  - *Semantic alignment*: **CLIPScore** ($2.5 \times \max(\cos(\mathbf{t}, \mathbf{v}), 0)$).
  - *Cross-Modal Discriminability*: **Recall@1**, **Recall@5**, and **Recall@10** on caption-to-image retrieval.
  - *Length & Complexity*: Average word count per generation.
  - *Reliability Metrics*: Schema validation pass rate on first attempt vs. after 1 retry, average object density, and relational triplet density.
- **Qualitative Comparison Gallery & Export**: Side-by-side comparative inspection of Ground Truth Reference vs. Qwen2.5-VL vs. BLIP-base with instant CSV export.

![Tab 3: Benchmark Dashboard](assets/screenshots/tab3_evaluation_metrics.png)
*Figure 5: Evaluation dashboard displaying quantitative metrics across systems on 40 Flickr30k test images, structured extraction validation rates, and side-by-side caption comparisons.*

---

## 📊 Benchmark Results & Comparative Analysis

The table below presents empirical results evaluated across a 40-image test split from **Flickr30k**, comparing **Qwen2.5-VL-3B-Instruct** (under concise and detailed prompting regimes) against **BLIP-base** and the **Human Reference Ceiling**:

| System | BLEU-4 ↑ | ROUGE-L ↑ | CIDEr ↑ | CLIPScore ↑ | Recall@1 ↑ | Recall@5 ↑ | Recall@10 ↑ | Avg Words |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BLIP-base (baseline)** | **0.2895** | 0.4703 | 0.6403 | 0.6967 | 0.7000 | 0.9500 | **1.0000** | 7.78 |
| **Qwen2.5-VL (short prompt)** | 0.2595 | **0.5082** | **0.7934** | 0.8066 | 0.9000 | **1.0000** | **1.0000** | 13.70 |
| **Qwen2.5-VL (detailed prompt)** | 0.0273 | 0.1454 | 0.0000 | **0.8508** | **1.0000** | **1.0000** | **1.0000** | 126.78 |
| *Human reference #1 (ceiling)* | *—* | *—* | *—* | *0.8160* | *0.9500* | *0.9750* | *1.0000* | *18.00* |

### Key Observations & Insights:
1. **The N-Gram Metric Paradox**:
   - `BLIP-base` scores slightly higher on BLEU-4 (`0.2895`) because human reference annotations in Flickr30k are very brief (averaging ~18 words) and formulaic (`"a man sitting on a chair"`). BLIP's compact output (7.78 words) aligns closely with this standard vocabulary.
   - `Qwen2.5-VL (short)` significantly outperforms BLIP on **ROUGE-L** (`0.5082` vs `0.4703`) and **CIDEr** (`0.7934` vs `0.6403`), indicating far superior consensus and descriptive accuracy.
   - `Qwen2.5-VL (detailed)` drops on n-gram overlap metrics (BLEU-4 `0.0273`, CIDEr `0.0000`) solely due to extreme length penalty—its rich 126-word paragraphs provide massive contextual depth that standard n-gram metrics penalize when matched against concise 1-sentence ground truths.
2. **Semantic Alignment & Retrieval Dominance (CLIPScore & Recall@K)**:
   - When evaluated on semantic faithfulness via **CLIPScore**, `Qwen2.5-VL (detailed)` achieves **0.8508**, surpassing even the human reference ceiling (**0.8160**).
   - In cross-modal retrieval, `Qwen2.5-VL (detailed)` achieves **100% Recall@1**, retrieving the exact correct matching image on the very first rank across every single test sample. `Qwen2.5-VL (short)` achieves **90% Recall@1**, compared to only **70%** for `BLIP-base`.

---

## 📐 Structured Semantic JSON Extraction

To evaluate the model's capacity for structured information extraction, images were processed against a rigid JSON schema requiring scene classification, object bounding labels, attributes, and subject-predicate-object relational triplets.

| Metric | Empirical Score | Description |
| :--- | :---: | :--- |
| **Evaluated Images** | **40** | Unseen Flickr30k benchmark subset |
| **Valid JSON (First Attempt)** | **97.5%** (39/40) | Zero-shot adherence to JSON schema syntax |
| **Valid JSON (After 1 Retry)** | **97.5%** (39/40) | Schema recovery via automated retry handler |
| **Avg Objects Extracted / Image** | **2.62** | Distinct physical entities identified |
| **Avg Relations Extracted / Image**| **1.74** | Discovered `[subject, predicate, object]` links |

```json
{
  "scene_type": "outdoor cafe",
  "objects": ["man", "coffee cup", "newspaper", "table", "chalkboard sign"],
  "attributes": {
    "man": ["white hair", "white beard", "glasses", "dark sweater"],
    "coffee cup": ["white ceramic", "steaming"]
  },
  "relations": [
    ["man", "holding", "newspaper"],
    ["coffee cup", "placed on", "table"],
    ["chalkboard sign", "located behind", "table"]
  ],
  "actions": ["reading newspaper", "sitting at table"],
  "mood": "peaceful, contemplative",
  "text_in_image": "The Daily Times AI Transforms Education and Jobs; Cafe Tea Coffee Snacks Wi-Fi",
  "keywords": ["cafe", "coffee", "newspaper", "reading", "morning"]
}
```

---

## 📂 Project Directory Structure

```text
├── assets/
│   ├── demo_images/             # Sample images (Biriyani, Memorial, Kolkata, old_man)
│   └── screenshots/             # Tab 1, Tab 2, Tab 3 Gradio application screenshots
├── config/
│   └── config.yaml              # Hyperparameters, prompt templates, and model checkpoints
├── data/
│   ├── caption_eval_metrics.csv # 40-image benchmark metrics table
│   └── caption_eval_structured.csv # JSON validation & semantic extraction metrics
├── docs/
│   ├── PROJECT_REPORT.md        # Comprehensive technical & architectural research report
│   └── BENCHMARK_ANALYSIS.md    # In-depth metric analysis and ablation breakdown
├── notebooks/
│   └── Multimodal_VLM.ipynb     # All-in-one Google Colab interactive notebook
├── src/
│   ├── __init__.py              # Package initializer
│   ├── config.py                # Configuration loader & validator
│   ├── models.py                # Unified model hub for Qwen2.5-VL, CLIP, and BLIP
│   ├── captioning.py            # Autoregressive captioning pipelines (short/detailed/BLIP)
│   ├── semantic_extractor.py    # Deep semantic analysis & structured JSON parser with retry
│   ├── vqa.py                   # Visual Question Answering inference module
│   ├── search_engine.py         # CLIP vector indexing & cosine similarity retrieval
│   └── evaluator.py             # COCO metrics, CLIPScore, and Recall@K benchmark suite
├── app.py                       # Unified 3-Tab Gradio web application
├── evaluate.py                  # Standalone CLI evaluation script
├── environment.yml              # Conda environment specification
├── requirements.txt             # Pinned pip dependencies
├── .gitignore                   # Git exclusion rules
└── README.md                    # Flagship project documentation
```

---

## ⚡ Installation & Quickstart

### Prerequisites
- Python 3.10+
- NVIDIA GPU with $\ge 12\text{ GB}$ VRAM (e.g., T4, RTX 3060, A10G, or Google Colab T4)
- CUDA 11.8+ or 12.1+

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/multimodal-vlm-project.git
cd multimodal-vlm-project
```

### 2. Environment Setup

**Using Conda (Recommended):**
```bash
conda env create -f environment.yml
conda activate multimodal-vlm
```

**Using Pip:**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

---

## 🚀 Usage Guide

### 1. Launching the Interactive Web Application
Run the modular Gradio application with local and public sharing enabled:
```bash
python app.py
```
Open your browser at `http://127.0.0.1:7860` to access:
- **Tab 1: Analyze**: Upload an image to generate dual captions, deep semantics, validated JSON, and perform VQA.
- **Tab 2: Semantic Search**: Upload any folder of images, build the vector index, and search via text queries or query images.
- **Tab 3: Evaluation**: Run benchmark evaluations on Flickr30k subsets and download metric CSVs.

### 2. Running Automated Evaluation via CLI
Run batch evaluation directly from the terminal without starting the web UI:
```bash
python evaluate.py --samples 40 --output_dir data --device cuda
```
Results will be displayed in formatted ASCII tables and exported to `data/caption_eval_metrics.csv` and `data/caption_eval_structured.csv`.

---

## 📓 Interactive Google Colab Notebook

The complete project is also bundled as a self-contained notebook:
- **Location**: `notebooks/Multimodal_VLM.ipynb`
- **Hardware Requirement**: Google Colab Free Tier T4 GPU (`Runtime -> Change runtime type -> T4 GPU`).
- Automatically installs required dependencies, downloads models, sets up the Gradio interface, and runs the evaluation suite in a single click.

---

## 📖 Citation

If you use this project or its benchmark results in your research, please cite:

```bibtex
@software{multimodal_vlm_2026,
  author = {Project Author},
  title = {Multimodal LLM-Based Automatic Image Captioning, Semantic Understanding, and Vector Search},
  year = {2026},
  url = {https://github.com/your-username/multimodal-vlm-project}
}

@article{qwen2025vl,
  title={Qwen2.5-VL: Enhancing Vision-Language Modeling with Dynamic Resolution and Tool-Use},
  author={Qwen Team},
  journal={arXiv preprint},
  year={2025}
}

@inproceedings{radford2021clip,
  title={Learning Transferable Visual Models From Natural Language Supervision},
  author={Radford, Alec and Kim, Jong Wook and Hallacy, Chris and others},
  booktitle={ICML},
  year={2021}
}

@inproceedings{li2022blip,
  title={BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation},
  author={Li, Junnan and Li, Dongxu and Xiong, Caiming and Hoi, Steven},
  booktitle={ICML},
  year={2022}
}
```

---

## 📄 License
This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
