**English** | [العربية](README.ar.md)

# Mirsad AI — Local Bilingual RAG System

> **Why Mirsad AI?** Built for researchers, students, and analysts who need to extract specific answers, citations, and data from dense or scanned PDFs without reading the entire document.

## Key Features
- **100% Local Execution:** Runs offline on Windows via Ollama (`qwen2.5:7b`) with FastAPI and NDJSON streaming.
- **Hybrid Retrieval + Reranking:** Combines dense vectors (`intfloat/multilingual-e5-base` in ChromaDB) with `BM25` via Reciprocal Rank Fusion (RRF), then reranks candidates with `BAAI/bge-reranker-v2-m3`.
- **PDF & OCR Pipeline:** Extracts text and tables using PyMuPDF and falls back to **EasyOCR** for scanned pages and image-embedded text.
- **Document Card & Table Preservation:** Keeps table captions attached to their tables, sends headers/column names with rows, and attaches a lightweight document card (e.g., DOI and publication dates) to the context.
- **Arabic RTL Fixes:** Corrects reversed Arabic characters (`لا`) and digits during ingestion.

## Screenshots
![Mirsad AI English Demo](assets/demo-en.png)
![Mirsad AI Arabic Demo](assets/demo-ar.png)

## Tech Stack
- **Backend:** Python 3.11, FastAPI, Uvicorn, NDJSON Streaming
- **LLM:** Ollama (`qwen2.5:7b`)
- **Vector Store & Embeddings:** ChromaDB, `intfloat/multilingual-e5-base`
- **Retrieval:** Hybrid Vector + BM25 (RRF), `BAAI/bge-reranker-v2-m3`
- **Ingestion:** PyMuPDF (`pymupdf`), EasyOCR

## Engineering Challenges & Solutions
- **Image-embedded information:** Handled via EasyOCR fallback for scanned pages and embedded lines.
- **Tables split from captions:** Structural chunking keeps each table paired with its caption in a dedicated chunk.
- **Cross-table confusion:** Each table row is sent alongside its table title and column headers.
- **Reversed Arabic glyphs & digits:** Fixed during the PDF reading/cleaning stage.
- **Missed metadata (DOI/dates):** Extracted into a document card and injected into the prompt context.

## Evaluation Results
*(Evaluated on two documents; automated grading uses keyword matching and may not catch every extra claim.)*
- **English scientific paper:** **32/34 (94%)** | Median first token: **1.71s** | Median total: **2.17s**
- **Arabic nutrition document (29 pages):** **26/27** automated checks

## Known Limitations
- Colloquial Arabic queries may fail even when the exact fact exists in the document.
- Full-document summarization is weak because the LLM only sees retrieved chunks.
- Similar tables on the same page can still occasionally be confused.
- Some cross-lingual queries (Arabic questions on English PDFs) may miss relevant evidence.
- The local 7B model may occasionally add details not present in the source.
- Designed for local single-user use (no authentication).

## Roadmap
- Query rewriting for colloquial Arabic questions.
- Full-document summarization pipeline.
- Expanded evaluation across more diverse PDFs.
- Latency reduction without sacrificing retrieval accuracy.

## Quick Start (Windows)
1. Clone the repository:
   ```powershell
   git clone [https://github.com/MansoorAlanazi/mirsad-ai.git](https://github.com/MansoorAlanazi/mirsad-ai.git)
   cd mirsad-ai
   ```
2. Create and activate a virtual environment, then install dependencies:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Ensure Ollama is running locally with `qwen2.5:7b` pulled:
   ```powershell
   ollama pull qwen2.5:7b
   ```
4. Start the server:
   ```powershell
   uvicorn api:app --port 8000
   ```
5. Open `http://127.0.0.1:8000` in your browser, upload a PDF, and start asking questions.