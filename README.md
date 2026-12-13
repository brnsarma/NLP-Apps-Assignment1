# Advanced NLP: Extractive vs. Generative QA Systems (SQuAD v2.0)

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Transformers](https://img.shields.io/badge/Transformers-v4.57.6-orange.svg)](https://huggingface.co/docs/transformers/index)
[![Ollama](https://img.shields.io/badge/Ollama-qwen3.8:27b-green.svg)](https://ollama.com/)

## 📖 Project Overview
This repository contains the architectural implementation, inference, and critical evaluation of two distinct Question Answering (QA) paradigms: **Extractive QA** (Encoder-only) and **Generative RAG QA** (Decoder-only). 

The system is evaluated on a stratified sample of the **SQuAD v2.0** dataset, requiring the models to not only extract/generate correct text spans but also correctly identify and flag *unanswerable* questions. The project implements rank-aware retrieval metrics from scratch and utilizes an LLM-as-a-Judge framework to evaluate generative outputs for groundedness and semantic relevance.

---

## 🏗️ System Architecture

Here is the detailed data flow and component architecture of the system:

![System Architecture](deliverables/architecture.png)

*(Note: The graph above illustrates the separation of the Extractive and Generative pipelines and the specific scripts invoked at each step.)*

```mermaid
graph TD
    %% Data Preparation
    A[SQuAD v2.0 Dataset] -->|HuggingFace Datasets| B(Data Preprocessing)
    B -->|Stratified Sampling| C[(squad_sample.json<br/>25 Answerable / 25 Unanswerable)]
    
    %% Pipeline A: Extractive
    C --> D[Pipeline A: Extractive QA]
    D -->|Tokenize & Window| E[RoBERTa-base<br/>deepset/roberta-base-squad2]
    E -->|Start/End Logits| F{Null Score Threshold}
    F -->|Score > Threshold| G[Extract Top-K Spans<br/>with Confidence Scores]
    F -->|Score < Threshold| H[Flag: Unanswerable]
    G --> I[(extractive_predictions.json)]
    H --> I
    
    %% Pipeline A Evaluation
    I --> J[Rank-Aware Evaluation]
    J -->|String Normalization| K["Recall, MRR, MAP"]
    K --> L[Recall Line Graph]
    K --> M[Calibration Analysis<br/>Low R1 vs High MRR]

    %% Pipeline B: Generative
    C --> N[Pipeline B: Generative RAG]
    N -->|Prompt Engineering<br/>Context + Q| O[Ollama API]
    O -->|CPU Inference| P[qwen3.8:27b]
    P -->|Strict Output Generation| Q[(generative_predictions.json)]
    
    %% Pipeline B Evaluation
    Q --> R[LLM-as-a-Judge]
    R -->|Prompt: Groundedness Check| P
    R -->|Prompt: Relevance Check| P
    P -->|Score 1-5| S[Faithfulness & Relevance<br/>Aggregate Scores]
    
    %% Styling
    classDef input fill:#f9f9f9,stroke:#333,stroke-width:2px;
    classDef pipeline fill:#e1f5fe,stroke:#0288d1,stroke-width:2px;
    classDef eval fill:#e8f5e9,stroke:#388e3c,stroke-width:2px;
    classDef file fill:#fff3e0,stroke:#f57c00,stroke-width:2px;
    
    class A,C input;
    class D,E,O,P pipeline;
    class J,K,R,S eval;
    class I,Q file;
```

### Architectural Decisions
1. **Extractive (Pipeline A):** Utilizes an encoder-only Transformer (RoBERTa) fine-tuned on SQuAD v2. It outputs start/end logit distributions. A null-score thresholding mechanism is applied to handle unanswerable questions dynamically rather than relying on text span extraction.
2. **Generative (Pipeline B):** A Decoder-only LLM (`qwen3.8:27b`) is deployed via Ollama. The retrieval step uses the gold SQuAD context (simulating a perfect retriever) to isolate the generator's reasoning and hallucination rates. The prompt strictly constrains the model to zero-shot generation based *only* on the context.
3. **Evaluation Mechanics:** 
   * *Extractive:* Evaluated via mathematical ranking metrics (Recall@K, MRR, MAP) after applying rigorous string normalization (lowercasing, removing punctuation/articles).
   * *Generative:* Evaluated via a secondary LLM context-window acting as a zero-shot evaluator (LLM-as-a-Judge) to score 1-5 on Faithfulness and Relevance.

---

## 📂 Project Structure

```text
├── data/
│   └── squad_sample.json          # Stratified 50-sample dataset
├── outputs/
│   ├── extractive_predictions.json # Top-K spans & confidence scores
│   ├── generative_predictions.json # Raw LLM text generation
│   └── generative_evaluations.json # LLM-as-a-Judge scores
├── deliverables/
│   ├── recall_at_k_plot.png       # Line graph for K=1..10
│   └── [screenshots]              # Execution & Virtual Lab proofs
├── src/
│   ├── data_prep.py               # Stratified sampling logic
│   ├── extractive_qa.py           # Pipeline A inference
│   ├── evaluate_extractive.py     # Rank-aware metrics (Scratch)
│   ├── find_calibration_cases.py  # Discrepancy isolation
│   ├── generative_qa.py           # Pipeline B inference
│   ├── evaluate_generative.py     # LLM-as-a-Judge implementation
│   └── plot_metrics.py            # Matplotlib visualization
├── requirements.txt
└── README.md
```

---

## 💻 Setup & Installation

### Hardware Context
- **Environment:** Windows 11, AMD Ryzen 9 8945HS, 64GB RAM.
- **Inference Constraint:** CPU inference was utilized for the 27B model due to the 2GB VRAM limit. Generation speeds averaged ~10-15s per query.

### Dependencies
```bash
# 1. Clone repository
git clone <your-repo-link>
cd NLP-Apps-Assignment1

# 2. Create virtual environment
python -m venv venv
.\venv\Scripts\activate

# 3. Install requirements
pip install -r requirements.txt

# 4. Pull the local LLM (requires Ollama installed)
ollama pull qwen3.8:27b
```

---

## 🚀 Execution Guide

Run scripts from the project root to ensure relative paths resolve correctly.

```bash
# 1. Data Preparation (Generates data/squad_sample.json)
python src/data_prep.py

# 2. Pipeline A (Extractive QA)
python src/extractive_qa.py
python src/evaluate_extractive.py

# 3. Pipeline B (Generative QA)
python src/generative_qa.py
python src/evaluate_generative.py

# 4. Analysis & Visualization
python src/plot_metrics.py
python src/find_calibration_cases.py
```

---

## 📊 Critical Analysis & Results

### Part I: Extractive QA (Rank-Aware Metrics)

**Metric Implementation:**
- **Recall@K:** Calculates the fraction of queries where the correct span is found within the top K predictions.
- **MRR (Mean Reciprocal Rank):** Averages the inverse rank of the first correct answer.
- **MAP (Mean Average Precision):** Calculates the mean of precision scores at each relevant rank across all queries.

**Results:**
- `Recall@1`: **0.72**
- `Recall@3`: **0.88**
- `Recall@10`: **0.88**
- `MRR`: **0.79**
- `MAP`: **0.7647**

**Analysis 1: Diminishing Returns**
The Recall@K graph demonstrates a hard plateau at K=3. While expanding the candidate pool from K=1 to K=2 yields a 10% gain, and K=2 to K=3 yields a 6% gain, K=4 through K=10 yield absolute zero additional utility. This indicates the model's architecture: it either confidently identifies the correct span within its top 3 logit distributions or fails entirely (often by misclassifying an answerable question as unanswerable).

**Analysis 2: Confidence Calibration & Low R@1 / High MRR**
Isolating queries with `Recall@1 = 0` but `MRR > 0` revealed specific calibration failures:
- *Over-generation:* For "Who ruled the duchy of Normandy", the model predicted *"Richard I of Normandy"* (Confidence: 0.82) at Rank 1, but the gold answer *"Richard I"* was at Rank 2 (Confidence: 0.09). The model identifies the entity but lacks fine-grained span boundary certainty.
- *Threshold misalignment:* The model occasionally assigns high confidence to the null/Unanswerable flag while hiding the correct answer at Rank 3 with near-zero confidence (e.g., 0.001). This reveals poor calibration between the `[CLS]` null logit and span logits.

### Part II: Generative / RAG QA (LLM-as-a-Judge)

**Metric Implementation:**
The LLM (`qwen3.8:27b`) was prompted to act as an objective evaluator, scoring outputs on a 1-5 scale.
- **Faithfulness:** Is the answer strictly derived from the provided context? (Hallucination check).
- **Answer Relevance:** Does the answer directly address the prompt without redundancy or evasion?

**Results:**
- `Average Faithfulness`: **5.00 / 5**
- `Average Relevance`: **3.40 / 5**

**Analysis: Judge Bias & Prompt Compliance**
The massive discrepancy between perfect Faithfulness and lower Relevance exposes a key behavior in RAG systems. The generator was strictly prompted to output "Unanswerable" if the context did not contain the answer. Because it strictly followed this instruction, it hallucinated zero times, resulting in a 5.00 Faithfulness score. 

However, when the model incorrectly flagged *answerable* questions as "Unanswerable" (false negatives), the Judge heavily penalized the Relevance score (assigning 1/5). This highlights a known bias in LLM-as-a-Judge frameworks: they heavily reward strict adherence to negative constraints (groundedness) even when it results in semantic evasion (irrelevance).

---

## 📸 Deliverables Included
- Execution logs (terminal screenshots) for both pipelines.
- BITS CSIS Virtual Lab environment screenshot.
- `recall_at_k_plot.png` (Matplotlib visualization).