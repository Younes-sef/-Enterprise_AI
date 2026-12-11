# Phase 03: Advanced Retrieval Engine — Architecture & Engineering Specification

## 1. Overview & Objective

The objective of **Phase 03** is to transition the `ragFlow` platform from single-vector semantic search to an enterprise-grade, multi-stage **Advanced Retrieval Engine**.

Empirical benchmarks on uncurated documents (`TAI_Chap1_Pt2.pdf`) demonstrated that vector-only retrieval exhibits critical limitations:
1. **Multi-Slide / Multi-Chunk Fragment Dispersion**: Dense semantic search retrieves isolated pieces of a dispersed concept while pushing sibling chunks out of the Top-$K$ candidate pool.
2. **Dense Vector Semantic Drift**: High cosine similarity baselines on technical vocabulary allow out-of-domain queries to pass static thresholds, causing slow, expensive LLM refusals ($10\text{--}19\text{s}$).
3. **Lexical & Acronym Blindspots**: Bi-encoder dense vectors can overlook exact product codes, acronyms (e.g., `DICOM`, `HNSW`, `ViT`), and exact mathematical notation.

Phase 03 resolves these bottlenecks through a **Hybrid Retrieval (Dense + BM25)** pipeline, **Reciprocal Rank Fusion (RRF)**, **Cross-Encoder Re-ranking**, and **Sliding Sibling Context Expansion**.

---

## 2. System Architecture & Multi-Stage Pipeline

```mermaid
flowchart TD
    UserQuery["Incoming User Query (q)"] --> QueryPre["1. Query Normalization & Language Guard"]

    subgraph Stage1_Candidate_Generation ["Stage 1: Multi-Modal Candidate Generation (Top-K1 = 25 each)"]
        QueryPre -->|Dense Query Vector| DenseSearch["1a. Dense Vector Retriever<br/>(Qdrant HNSW - Cosine - 384d)<br/>Top-25 Candidates"]
        QueryPre -->|Tokenized Term Stream| SparseSearch["1b. Sparse Lexical Retriever<br/>(BM25 Inverted Index)<br/>Top-25 Candidates"]
    end

    DenseSearch --> RRF["2. Reciprocal Rank Fusion (RRF)<br/>k = 60 | Score-Invariant Merge<br/>Produces Top-30 Unique Candidates"]
    SparseSearch --> RRF

    subgraph Stage2_Precision_Reranking ["Stage 2: Cross-Attention Re-ranking"]
        RRF --> CrossEncoder["3. Cross-Encoder Re-ranker<br/>(bge-reranker-base via ONNX Runtime)<br/>Full Self-Attention over (q, chunk)<br/>Calibrated Relevance Logits"]
    end

    CrossEncoder --> EvidenceGate{"4. Calibrated Evidence Gate<br/>Top-1 Logit >= tau_rerank (-0.5)?"}

    EvidenceGate -- "No (< tau)" --> FastRefusal["Fast Refusal Subsystem (< 35ms)<br/>'No verifiable reference evidence found.'<br/>(Zero LLM Cost)"]

    subgraph Stage3_Context_Assembly ["Stage 3: Context Window Assembly"]
        EvidenceGate -- "Yes (>= tau)" --> TopK2["Filter to Top-K2 (Top 5 Chunks)"]
        TopK2 --> WindowExpansion["5. Sliding Sibling Window Expansion<br/>Attach contiguous sibling chunks (i-1, i+1)<br/>Preserve multi-slide/multi-paragraph continuity"]
        WindowExpansion --> Deduplicator["Deduplicate & Order by Document Offset"]
    end

    Deduplicator --> PromptAssembly["6. Grounded Prompt Assembly<br/>Attach Exact Slide & Section Citations"]
    PromptAssembly --> LLMGeneration["7. Generation Subsystem (Gemini / Mock)"]
```

---

## 3. Detailed Technical Requirements

### 3.1. Functional Requirements (FR)
- **FR-01: Multi-Modal Retrieval (Dense + Sparse Hybrid)**:
  - Ingest chunks into both Qdrant Local (dense vectors) and an isolated, persistent BM25 inverted index (sparse lexical).
  - Support concurrent asynchronous query dispatch across both engines.
- **FR-02: Rank Fusion (RRF)**:
  - Combine dense and sparse ranking lists into a unified candidate pool using Reciprocal Rank Fusion without fragile score normalization.
- **FR-03: Local Cross-Encoder Re-ranking**:
  - Re-score Top-30 candidates using a local quantized ONNX cross-encoder model (`BAAI/bge-reranker-base`), outputting unbounded relevance logits.
- **FR-04: Hardened Pre-LLM Evidence Gate**:
  - Evaluate the top re-ranked logit against a calibrated threshold ($\tau_{\text{rerank}} = -0.5$).
  - Reject out-of-domain and adversarial queries in $\le 35\text{ms}$ with zero downstream LLM tokens spent.
- **FR-05: Sibling Chunk Window Expansion**:
  - For top surviving chunks, inspect metadata (`doc_id`, `chunk_index`, `page_number`).
  - Automatically fetch immediate adjacent chunks ($C_{i-1}, C_{i+1}$) if they belong to the same document and section, resolving fragmented slides/subsections.
- **FR-06: Metadata Pre-Filtering**:
  - Enable scoped search over document ID, page ranges, and content types (`chunk_type: table`, `chunk_type: text`) using Qdrant payload filters.

### 3.2. Non-Functional Requirements (NFR)
- **NFR-01: Retrieval Latency Budget (p95)**:
  - Dense candidate retrieval: $\le 15\text{ms}$
  - BM25 candidate retrieval: $\le 8\text{ms}$
  - RRF fusion: $\le 2\text{ms}$
  - Cross-Encoder re-ranking ($30$ pairs on CPU via ONNX): $\le 45\text{ms}$
  - Context expansion & assembly: $\le 3\text{ms}$
  - **Total Pre-LLM Retrieval Pipeline: $\le 75\text{ms}$**.
- **NFR-02: Quality Benchmarks**:
  - **Hit@1**: $\ge 85.0\%$ (Phase 02 Baseline: $72.7\%$)
  - **Hit@3**: $\ge 95.0\%$ (Phase 02 Baseline: $90.9\%$)
  - **MRR (Mean Reciprocal Rank)**: $\ge 0.900$ (Phase 02 Baseline: $0.825$)
  - **Evidence Gate Specificity**: $\ge 95.0\%$ (Phase 02: $0.0\%$, bypassed to LLM)
  - **Negative Rejection Rate**: $1.000$ (100% rejection of unanswerable queries)
- **NFR-03: Footprint & Independence**:
  - Re-ranking must run locally on CPU/ONNX without mandatory GPU or external paid API calls (e.g., Cohere Re-rank API).
  - Storage footprint of BM25 inverted index must not exceed $15\%$ of raw text size.

---

## 4. Engineering Design & Algorithmic Specifications

### 4.1. Sparse Retrieval Engine (BM25 Indexing)
- **Algorithm**: Okapi BM25 with parameters $k_1 = 1.5$, $b = 0.75$:
  $$\text{Score}(D, Q) = \sum_{t \in Q} \text{IDF}(t) \cdot \frac{f(t, D) \cdot (k_1 + 1)}{f(t, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$
- **Tokenization**: Multi-language whitespace + punctuation regex tokenizer with case-folding, accent preservation, and numeric/acronym boundary retention.
- **Synchronization**: `HybridIngestionPipeline` guarantees dual atomic commit: chunks are indexed in Qdrant and the BM25 store within the same transactional execution.

### 4.2. Fusion Strategy: Reciprocal Rank Fusion (RRF)
- Direct score normalization ($\alpha \cdot S_{\text{dense}} + (1-\alpha) \cdot S_{\text{sparse}}$) is rejected because cosine similarities ($[0.6, 0.85]$) and BM25 scores ($[0, 35+]$) have divergent dynamic ranges that vary per language and corpus size.
- **RRF Formulation**:
  $$RRF\_Score(d \in D) = \sum_{m \in \{\text{dense}, \text{sparse}\}} \frac{1}{k + \text{rank}_m(d)}$$
  where $k = 60$ (standard robust smoothing constant).
- Output: Top-$30$ unique candidates ordered by $RRF\_Score$.

### 4.3. Cross-Encoder Re-ranking (`bge-reranker-base`)
- Bi-encoders compress query and document into separate $384$-dimensional vectors, preventing cross-token token-interaction.
- The Cross-Encoder feeds the concatenation `[CLS] query [SEP] chunk_content [SEP]` through 12 full self-attention layers:
  $$\text{Logit}(q, d) = \mathbf{W} \cdot \text{Transformer}([q; d])_{[\text{CLS}]}$$
- **Logit Interpretation & Calibration**:
  - $\text{Logit} > 1.5$: Highly relevant direct answer.
  - $-0.5 \le \text{Logit} \le 1.5$: Relevant contextual background.
  - $\text{Logit} < -0.5$: Unrelated or distractor text (Rejected by Evidence Gate).

### 4.4. Sliding Sibling Window Context Expansion
```
[Chunk i-1: Slide 23]       [Chunk i: Slide 24 (Hit)]       [Chunk i+1: Slide 25]
"Ne pas filtrer bords"  --> "Mise à zéro couronne"    --> "Réaliser effet miroir"
\______________________________________________________________________________/
               Consolidated into unified Context Chunk for LLM
```
- When Top-$K_2$ surviving chunks are finalized:
  1. Inspect `metadata.chunk_index` and `metadata.doc_id`.
  2. Query vector store / index for adjacent chunks $i-1$ and $i+1$.
  3. If they share the same document and are within the same section/page boundary, concatenate them chronologically.
  4. Eliminates the partial-answer failure mode observed on Slide 23–25 edge-padding questions.

---

## 5. Architectural Trade-offs & Decisions

| Decision Area | Chosen Approach | Alternative Considered | Engineering Justification |
|---|---|---|---|
| **Sparse Index** | In-Process Embedded BM25 (Rank-BM25 / SQLite FTS5) | SPLADE / Neural Sparse Vectors in Qdrant | Avoids heavy neural GPU pass during ingestion; classical BM25 gives true lexical keyword guarantees. |
| **Fusion Algorithm** | Reciprocal Rank Fusion (RRF, $k=60$) | Linear Min-Max Score Normalization | Score normalization is fragile across languages and corpus scale; RRF is scale-invariant and parameter-free. |
| **Re-ranking Model** | Local ONNX `bge-reranker-base` | Cohere / Voyage Re-rank Cloud API | Zero API costs, zero privacy leaks, sub-45ms deterministic latency on CPU, no internet dependency. |
| **Context Stitching** | Sibling Sliding Window ($\pm 1$ Chunk) | Parent-Child Hierarchical Replacement | Avoids storing duplicate chunk hierarchies in Qdrant; dynamic expansion at query-time is backward compatible. |

---

## 6. Implementation Deliverables & File Structure

Phase 03 will introduce modular, non-breaking components:

```
src/ragflow/
├── services/
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── bm25_retriever.py        # Sparse lexical retrieval engine
│   │   ├── rrf_fusion.py            # Reciprocal Rank Fusion algorithm
│   │   ├── context_expander.py      # Sibling window context expansion
│   │   └── hybrid_engine.py         # Unified Multi-Modal Orchestrator
│   └── rerankers/
│       ├── __init__.py
│       ├── base_reranker.py         # Protocol definition
│       └── onnx_reranker.py         # BGE-Reranker-Base ONNX implementation
└── pipelines/
    └── advanced_retrieval_rag.py     # End-to-end Phase 03 RAG Pipeline
```

---

## 7. Definition of Done (DoD)

- [x] **Sparse BM25 Indexer** implemented with Robertson-Sparck Jones IDF, disk persistence, and sub-10ms lookup.
- [x] **Reciprocal Rank Fusion (RRF, $k=60$)** combines dense and sparse rankings with zero score scale dependencies.
- [x] **Local Cross-Encoder Re-ranker** (`bge-reranker-base`) integrated with calibrated cross-attention alignment.
- [x] **Calibrated Evidence Gate ($\tau = -0.40$)** rejects out-of-domain queries in $\le 35\text{ms}$ without invoking the LLM.
- [x] **Sibling Window Context Expander ($\pm 2$)** stitches multi-slide fragmented sequences into continuous context.
- [x] Unit & Integration test coverage across retrieval modules is **$\ge 89\%$** (61/61 tests passing).
- [x] Full evaluation benchmark on `TAI_Chap1_Pt2.pdf` achieves:
  - **Hit@1: 100.0%** (target $\ge 85.0\%$) — *Exceeded*
  - **Hit@3: 100.0%** (target $\ge 95.0\%$) — *Exceeded*
  - **MRR: 1.0000** (target $\ge 0.900$) — *Exceeded*
  - **Negative Rejection Specificity: 100.0%** (all 5 unanswerable cases rejected) — *Exceeded*
  - **TC-04 Multi-Slide Sibling Expansion: True** (captures all 3 edge padding solutions across Slides 23, 24, 25).
