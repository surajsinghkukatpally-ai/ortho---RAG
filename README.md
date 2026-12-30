# CoVe-OrthoRAG: A Verified Hybrid RAG Framework for Clinical Decision Support in Knee Arthroplasty

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-bfloat16-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![LLM](https://img.shields.io/badge/LLM-MedGemma--27B--IT-0B4F8A)](https://huggingface.co/google/medgemma-27b-it)
[![Embeddings](https://img.shields.io/badge/Embeddings-BAAI%2Fbge--m3-2E7D32)](https://huggingface.co/BAAI/bge-m3)
[![Vector DB](https://img.shields.io/badge/Retrieval-FAISS%20%2B%20BM25%20%2B%20RRF-D96B27)](https://github.com/facebookresearch/faiss)
[![Affiliation](https://img.shields.io/badge/IIT%20Guwahati-M.Tech.%20Thesis-800000)](https://www.iitg.ac.in/)

> **M.Tech. Thesis Project** — Jyoti and Bhupat Mehta School of Health Sciences and Technology (JBMSHST), **IIT Guwahati**  
> **Author:** Suraj Singh  |  **Supervisor:** Dr. Teena Sharma (Mehta Family School of Data Science & AI, IIT Guwahati)

---

## Overview

**CoVe-OrthoRAG** is an evidence-grounded, self-verifying **Retrieval-Augmented Generation (RAG)** pipeline designed for preoperative and consultative clinical decision support in **Primary and Revision Knee Arthroplasty**.

Standalone medical LLMs rely solely on static parametric memory—making them prone to **hallucinated surgical protocols**, outdated knowledge, and **zero verifiable citations**. Conversely, standard dense-only RAG pipelines struggle on orthopaedic literature due to three bottlenecks:
1. **Lexical Blindness:** Dense embeddings often miss exact orthopaedic scores, bone-defect codes, and implant terms (e.g., *AORI Type 2B*, *Feller patellar score*, antibiotic spacer dosages).
2. **Context Truncation:** Fixed-length character splitting cuts multi-step surgical workflows and clinical tables mid-passage.
3. **Unverified Decoding:** Single-pass generation never checks whether generated claims are actually supported by the retrieved passages.

**CoVe-OrthoRAG** addresses all three bottlenecks through **Hybrid Dense + Lexical Retrieval (RRF)**, **Parent–Child Context Expansion**, and **4-Step Factored Chain-of-Verification (CoVe)**.

---

## Key Architectural Contributions

- **1. Hybrid Retrieval via Reciprocal Rank Fusion (`FAISS + BM25 + RRF`):**  
  Pairs dense semantic vectors (`BAAI/bge-m3` indexed in `FAISS IndexFlatIP`) with sparse lexical term matching (`Okapi BM25`), fusing top-96 candidate lists via calibration-free **Reciprocal Rank Fusion ($k = 60$)** before joint cross-encoder reranking (`BAAI/bge-reranker-v2-m3`, top-24 $\rightarrow$ top-12).
- **2. Parent–Child Context Expansion (`window = 1`):**  
  Decouples search granularity from generation context—matching focused 1,000-character child chunks (100-char overlap) for sharp retrieval precision, then stitching $\pm 1$ same-page neighbouring chunks (with overlap deduplication) so complete surgical steps and tables remain intact.
- **3. 4-Step Factored Chain-of-Verification (`CoVe`):**  
  Wraps `MedGemma-27B-IT` (`bfloat16`, deterministic `temperature = 0.0`) in an automated self-audit loop:
  1. **Draft:** Generate an initial cited clinical answer from retrieved Parent passages.
  2. **Plan:** Formulate 3 targeted fact-checking questions probing critical clinical claims in the draft.
  3. **Independent Verify (Factored):** Answer each verification question using **only the retrieved textbook passages—with the draft completely hidden** to eliminate confirmation bias (sycophancy).
  4. **Revise:** Prune unsupported claims and resolve contradictions before returning the final response.

---

## End-to-End Pipeline Architecture

```mermaid
flowchart TB
    subgraph StageA["STAGE A: Offline Corpus Preparation & Dual Indexing"]
        A1["Orthopaedic Textbook Corpus<br/>(Knee Arthroplasty PDFs)"] --> A2["Child & Parent Chunking<br/>(1,000-char Child + ±1 Same-Page Parent)"]
        A2 --> A3["Dense Vector Index<br/>FAISS (IndexFlatIP) + BGE-M3"]
        A2 --> A4["Sparse Lexical Index<br/>Okapi BM25 (rank_bm25)"]
    end

    subgraph StageB["STAGE B: Query-Time Hybrid Retrieval & Context Expansion"]
        Q["Clinical Query<br/>(Orthopaedic Case)"] --> B1["Dense Semantic Search<br/>(Top-96)"]
        Q --> B2["Sparse BM25 Search<br/>(Top-96)"]
        A3 -.-> B1
        A4 -.-> B2
        B1 --> B3["Reciprocal Rank Fusion<br/>(RRF, k = 60 → Top-24)"]
        B2 --> B3
        B3 --> B4["Cross-Encoder Reranker<br/>(bge-reranker-v2-m3 → Top-12)"]
        B4 --> B5["Parent Context Expansion<br/>(±1 Neighbour Stitching)"]
    end

    subgraph StageC["STAGE C: Factored Chain-of-Verification (MedGemma-27B-IT, temp = 0.0)"]
        B5 --> C1["1. Draft Answer<br/>(Grounded + Cited)"]
        C1 --> C2["2. Plan Checks<br/>(3 Fact-Check Questions)"]
        C2 --> C3["3. Independent Verify<br/>(Context ONLY — Draft Hidden)"]
        C3 --> C4["4. Revised Answer<br/>(Prune Unsupported Claims)"]
    end

    subgraph StageD["STAGE D: Quantitative & Clinical Evaluation"]
        C4 --> D1["ROUGE-1/L · METEOR · BERTScore F1 · Retrieval NDCG@k · Wilcoxon Signed-Rank Test"]
    end
```

*(Optional high-resolution schematic: place `pipeline_schematic_poster.png` inside `assets/` to embed the publication figure directly.)*

---

## Preliminary Ablation Results

Experiments were conducted on an **NVIDIA A100-SXM4-80GB** GPU using **`google/medgemma-27b-it`** (`torch.bfloat16`, greedy decoding `temp = 0.0`), **`BAAI/bge-m3`**, and **`BAAI/bge-reranker-v2-m3`** across surgeon-validated knee-arthroplasty queries.

### 1. Mean Scores Across Completed Queries
| Configuration | $n$ | ROUGE-1 | ROUGE-L | METEOR | BERTScore F1 | Avg Latency (s) |
|---|---:|---:|---:|---:|---:|---:|
| `RAG` *(Dense Baseline: FAISS + BGE-M3)* | 15 | 0.1836 | 0.1145 | 0.1299 | 0.8306 | 14.24 |
| **`RAG_Hybrid` *(+ BM25 + RRF, k=60)*** | **15** | **0.2005** | **0.1266** | **0.1259** | **0.8307** | **11.81** |
| `RAG_Hybrid_Parent` *(window = 1)* | 7 | 0.1639 | 0.1107 | 0.0913 | 0.8278 | 12.33 |
| **`RAG_Hybrid_Parent_CoVe` *(3 checks/q)*** | **7** | **0.2006** | **0.1195** | **0.1330** | **0.8293** | **52.34** |
| `Vanilla LLM` *(No RAG, Parametric Only)* | 15 | 0.2571 | 0.1401 | 0.2216 | 0.8217 | 35.86 |

### 2. Paired Head-to-Head on Common Subset ($n = 7$ Queries)
| Configuration | ROUGE-1 ($n=7$) | METEOR ($n=7$) | BERTScore F1 ($n=7$) |
|---|---:|---:|---:|
| `RAG` *(Dense Only)* | 0.1736 | 0.1151 | 0.8247 |
| `RAG_Hybrid` *(+ BM25 + RRF)* | 0.1977 | 0.1069 | 0.8249 |
| `RAG_Hybrid_Parent` *(Unverified Draft)* | 0.1639 | 0.0911 | 0.8279 |
| **`RAG_Hybrid_Parent_CoVe` *(Verified)*** | **0.2006** | **0.1330** | **0.8293** |
| `Vanilla LLM` *(No RAG)* | 0.2750 | 0.2074 | 0.8194 |

### Key Empirical Takeaways
- **Hybrid BM25 + RRF Rescue:** `BM25` contributed **32% of final top-12 passages** from outside the dense top-24 across **15/15 (100%)** queries, improving **ROUGE-L by +10.6%** (`0.1145 → 0.1266`, paired Wilcoxon $p = 0.074$).
- **Factored CoVe Hallucination Catch Rate:** Hidden-draft verification flagged **8/21 (38.1%) unsupported clinical checks** across 4/7 drafts, lifting **ROUGE-1 by +22.4%** (`0.1639 → 0.2006`) and **METEOR by +45.7%** (`0.0913 → 0.1330`) over its unverified draft and reaching the highest RAG **BERTScore (`0.8293`)**.
- **Semantic Fidelity vs. Uncited Verbosity:** While `Vanilla LLM` achieved higher surface n-gram recall due to verbose 148-word parametric responses (vs. 45–68 words for grounded RAG on a single indexed book), **all RAG configurations outperformed Vanilla LLM on contextual semantic fidelity (BERTScore F1)** while providing verifiable textbook citations.

---

## Tech Stack

| Layer | Tools & Models |
|---|---|
| **Generator LLM** | `google/medgemma-27b-it` (`PyTorch`, `bfloat16`, deterministic `do_sample=False`) |
| **Dense Bi-Encoder** | `BAAI/bge-m3` + `FAISS` (`IndexFlatIP` with L2-normalized cosine similarity) |
| **Sparse Lexical Retriever** | `rank_bm25` (Okapi BM25) + Reciprocal Rank Fusion ($k = 60$) |
| **Cross-Encoder Reranker** | `BAAI/bge-reranker-v2-m3` |
| **Orchestration & Parsing** | `Python`, `LangChain`, `Hugging Face Transformers`, `pdfplumber` |
| **Evaluation & Statistics** | `ROUGE-1/L`, `METEOR`, `BERTScore`, `SciPy` (Wilcoxon signed-rank test) |

---

## Suggested Repository Structure

```text
CoVe-OrthoRAG/
├── notebooks/
│   └── CoVe_OrthoRAG_Ablation_Experiments.ipynb   # End-to-end A100 evaluation notebook
├── src/
│   ├── ingest.py                                  # PDF parsing, integrity check & dual indexing
│   ├── retriever.py                               # FAISS + BM25 + RRF + Cross-Encoder + Parent expand
│   ├── cove.py                                    # 4-step Factored Chain-of-Verification loop
│   └── evaluate.py                                # ROUGE, METEOR, BERTScore & Wilcoxon stats
├── assets/
│   ├── pipeline_schematic_poster.png              # System architecture diagram
│   └── results_comparison.png                     # Two-panel ablation comparison chart
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/<your-username>/CoVe-OrthoRAG.git
cd CoVe-OrthoRAG
pip install torch transformers accelerate faiss-cpu rank-bm25 FlagEmbedding langchain pdfplumber evaluate rouge-score bert-score nltk scipy
```

### 2. Authenticate Hugging Face (for Gated `MedGemma-27B-IT`)
```bash
huggingface-cli login
```

### 3. Run the Ablation Notebook / Pipeline
Open `notebooks/CoVe_OrthoRAG_Ablation_Experiments.ipynb` on an 80 GB GPU environment (or run modular scripts under `src/`) with textbook PDFs placed in `data/books/`.

---

## Ongoing Phase 2 Roadmap
- [ ] **Full 8-Textbook Corpus Indexing:** Automated SHA-256 & page-count PDF integrity validation.
- [ ] **Memory-Efficient Long Context:** Enable PyTorch **Scaled Dot-Product Attention (`sdpa`)** + 12k-char prompt cap to eliminate quadratic `eager`-attention OOM on expanded parent passages, plus batched parallel Step-3 CoVe checks.
- [ ] **Semantic Boundary Chunking:** Embedding-similarity topic-shift splitting vs. fixed character windows.
- [ ] **Multi-LLM & Clinical Validation:** 7-condition ablation across 4 open-weight LLMs, isolated `NDCG@k` retrieval benchmarking, Holm–Bonferroni multiple-testing correction, and blinded orthopaedic clinician hallucination audit (with AIIMS Guwahati collaborators).

---

## Acknowledgements
Sincere gratitude to **Dr. Teena Sharma** (MFSDSAI, IIT Guwahati) for supervision and guidance, JBMSHST & MFSDSAI at **IIT Guwahati**, orthopaedic clinical collaborators at **AIIMS Guwahati**, and Rushikesh Balaji Khot for the baseline ArthroRAG foundation.

## Citation
```bibtex
@mastersthesis{singh2026coveorthorag,
  title  = {CoVe-OrthoRAG: A Verified Hybrid RAG Framework for Clinical Decision Support in Knee Arthroplasty},
  author = {Singh, Suraj},
  school = {Indian Institute of Technology Guwahati},
  year   = {2026}
}
```
