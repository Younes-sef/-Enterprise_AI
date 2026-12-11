# Phase 02: Advanced Document Processing

## 1. Overview & Objective

The objective of Phase 02 is to build an advanced, structure-aware document ingestion pipeline that transforms uncurated documents (PDF, DOCX, Markdown, TXT) into high-fidelity, semantically coherent chunks with rich metadata.

By moving beyond naive character splitting, this phase preserves document structure (headings, sections, tables) and eliminates extraction noise (repeated headers, footers, page artifacts) before vectors are indexed in Qdrant.

---

## 2. Ingestion Pipeline Architecture

```mermaid
flowchart TD
    A["Input Documents"]
    
    subgraph Parsing["1. Document Parsing"]
        A --> B["PDF / DOCX / MD / TXT Parser"]
        B --> C["Extract Text, Headings, Tables, Pages"]
    end

    subgraph Cleaning["2. Text Cleaning"]
        C --> D["Remove Repeated Headers / Footers"]
        D --> E["Normalize Text & Preserve Content"]
    end

    subgraph Chunking["3. Structure-Aware Chunking"]
        E --> F["Detect Headings & Sections"]
        F --> G["Split by Sections & Paragraphs"]
        G --> H["Recursive Splitter Fallback"]
        H --> I["Final Chunks"]
    end

    subgraph Metadata["4. Metadata Attachment"]
        I --> J["Attach Document & Section Metadata"]
    end

    subgraph Indexing["5. Embedding & Indexing"]
        J --> K["Embedding Model"]
        K --> L[("Qdrant Vector Database")]
    end

    L --> M["Ready for Phase 2.2 Retrieval"]
```

---

## 3. Detailed Processing Stages

### Stage 1: Document Parsing
- **Multi-Format Ingestion:** Specialized parsers for PDF, DOCX, Markdown (`.md`), and plain text (`.txt`).
- **Structural Extraction:** Extract raw text alongside structural elements:
  - Document headings and hierarchy levels (`H1`, `H2`, `H3`).
  - Native tables extracted and converted into clean **Markdown format**.
  - Precise page boundaries and block bounding coordinates.

### Stage 2: Text Cleaning & Normalization
- **Artifact Removal:** Statistical frequency detection across pages to identify and strip recurring running headers, footers, and page numbers.
- **Whitespace & Encoding Normalization:** Fix hyphenated line breaks (words split across lines), normalize Unicode quotation marks and ligatures, while preserving intentional code and tabular indentation.

### Stage 3: Structure-Aware Chunking
- **Section & Heading Boundary Splitting:** Chunks are created along natural semantic boundaries (sections, headings, subheadings, paragraphs).
- **Table Integrity:** Tables are maintained as self-contained atomic chunks so relational and numerical context is never split across arbitrary boundaries.
- **Recursive Fallback:** If a section or paragraph exceeds the maximum token limit (`MAX_CHUNK_TOKENS = 500`), the recursive token splitter gracefully splits it into smaller sub-chunks with overlap.

### Stage 4: Metadata Attachment
Every final chunk is enriched with hierarchical audit and retrieval metadata:
- `doc_id`: Unique deterministic document checksum (SHA-256).
- `chunk_id`: Deterministic UUIDv5 identifier.
- `section_title`: Hierarchical path of the section (e.g. `Architecture > Storage Layer > Clustering`).
- `chunk_type`: Content classification (`text`, `table`, `code`, `heading`).
- `page_number`: Exact source page number.
- `file_name` & `source`: Canonical source file information.

### Stage 5: Embedding & Indexing
- **Batch Processing:** Embeddings generated in streaming batches (`EMBEDDING_BATCH_SIZE=64`) using `BAAI/bge-small-en-v1.5` with Tenacity retry resilience.
- **Qdrant Storage:** Idempotent upsert into Qdrant Local with complete payload metadata, ready for advanced retrieval in Phase 2.2.

---

## 4. Implementation Plan & Deliverables

1. **`services/loaders/advanced_parser.py`:**
   - Multi-format parser for PDF (via `pdfplumber`), DOCX (via `python-docx`), Markdown, and plain text.
   - Extracts structured text, headings, and Markdown-formatted tables.
2. **`services/cleaners/text_cleaner.py`:**
   - Repeated header/footer stripper and whitespace/hyphenation normalizer.
3. **`services/splitters/structure_splitter.py`:**
   - Section- and heading-aware chunker with recursive fallback for oversized paragraphs.
4. **`tests/unit/test_advanced_processing.py`:**
   - Unit tests covering table extraction fidelity, header/footer removal, and structure-aware chunking.
5. **`tests/integration/test_advanced_ingestion.py`:**
   - Integration tests verifying parsing $\rightarrow$ cleaning $\rightarrow$ chunking $\rightarrow$ indexing into Qdrant.

---

## 5. Definition of Done (DoD)

- [x] All 4 formats (`.pdf`, `.docx`, `.md`, `.txt`) successfully parsed through the unified parser.
- [x] Tables accurately converted into Markdown without losing column-header associations.
- [x] Running headers and footers stripped without corrupting body text.
- [x] Chunks align to heading/section boundaries with `section_title` metadata attached.
- [x] Ingestion into Qdrant is idempotent with zero duplicate points.
- [x] Test coverage across all new parsing, cleaning, and chunking modules is $\ge 85\%$ (Achieved: **87%**).
- [x] Phase 02 benchmark metrics: Hit@3 = **1.00**, MRR = **0.9286**, Negative Rejection = **1.00**.
