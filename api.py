import json
import os
import re
import shutil
import threading
import time

import requests
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from embeddings.embedding_model import EmbeddingModel
from generation.llm import LocalLLM
from generation.prompt_templates import SYSTEM_PROMPT
from ingestion.chunking import chunk_pages
from ingestion.doc_card import build_doc_card
from ingestion.pdf_loader import load_pdf
from ingestion.text_cleaner import clean_text
from retrieval.retriever import Retriever
from vectorstore.chroma_store import ChromaStore

app = FastAPI(title="Mirsad AI API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "data/uploads"
DOC_CARDS_PATH = "data/doc_cards.json"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(os.path.dirname(DOC_CARDS_PATH), exist_ok=True)

MIN_K = 2
MAX_K = 5
CANDIDATE_K = 13

embedder = EmbeddingModel()
store = ChromaStore(persist_dir="data/chroma_db", collection_name="mirsad_docs")
retriever = Retriever(embedder, store)
llm = LocalLLM()

OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"
OLLAMA_MODEL = "qwen2.5:7b"
ollama_session = requests.Session()


def warm_up_ollama():
    """يحمّل qwen عند تشغيل الخادم حتى لا ينتظر أول سؤال."""
    try:
        r = requests.post(OLLAMA_CHAT_URL, timeout=300, json={
            "model": OLLAMA_MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "stream": False,
            "keep_alive": "30m",
            "options": {"num_ctx": 8192, "num_batch": 512, "num_predict": 1},
        })
        r.raise_for_status()
        print("✅ qwen جاهز")
    except requests.RequestException as e:
        print(f"تعذر تحميل qwen: {e}")


threading.Thread(target=warm_up_ollama, daemon=True).start()


def load_doc_cards() -> dict:
    if os.path.exists(DOC_CARDS_PATH):
        try:
            with open(DOC_CARDS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
        except Exception as e:
            print(f"تعذر قراءة {DOC_CARDS_PATH}: {e}")
    return {}


def save_doc_cards(cards: dict) -> None:
    with open(DOC_CARDS_PATH, "w", encoding="utf-8") as f:
        json.dump(cards, f, ensure_ascii=False, indent=2)


doc_cards = load_doc_cards()


class ChatRequest(BaseModel):
    question: str
    top_k: int = MAX_K


def label_table_rows(text: str) -> str:
    """يكتب كل صف جدول مع عنوان الجدول وأسماء الأعمدة، حتى لا يخلط النموذج بين الجداول."""
    lines = text.split("\n")
    if len(lines) < 4 or not lines[1].startswith("|") or not lines[2].startswith("| ---"):
        return text
    caption = lines[0]
    header = [c.strip() for c in lines[1].strip("|").split("|")]
    out = [caption]
    for line in lines[3:]:
        cells = [c.strip() for c in line.strip("|").split("|")]
        values = "; ".join(f"{h} = {v}" for h, v in zip(header[1:], cells[1:]))
        out.append(f"- [{caption}] {header[0]} \"{cells[0]}\": {values}")
    return "\n".join(out)


@app.get("/")
def serve_home():
    return FileResponse("index.html")


@app.get("/api/status")
def status():
    return {"status": "online", "chunks_indexed": len(retriever.all_docs)}


@app.get("/api/files")
def list_files():
    file_counts = {}
    for doc in retriever.all_docs:
        src = doc.get("metadata", {}).get("source", "unknown.pdf")
        file_counts[src] = file_counts.get(src, 0) + 1
    files = [{"name": name, "chunks": count} for name, count in sorted(file_counts.items())]
    return {"files": files, "total_chunks": len(retriever.all_docs)}


@app.post("/api/chat/stream")
def chat_stream(req: ChatRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="السؤال فارغ.")

    t0 = time.perf_counter()
    hits = retriever.retrieve(
        question,
        top_k=min(max(req.top_k, MIN_K), MAX_K),
        candidate_k=CANDIDATE_K,
    )
    t1 = time.perf_counter()

    def event_generator():
        if not hits:
            yield json.dumps({"type": "sources", "sources": []}) + "\n"
            yield json.dumps({"type": "token", "content": "لم أجد معلومات مطابقة في المستندات المرفوعة."}) + "\n"
            return

        seen_sources = set()
        cards, context_parts, sources = [], [], []
        for i, h in enumerate(hits, start=1):
            meta = h.get("metadata", {})
            source_name = meta.get("source", "document.pdf")
            page_num = meta.get("page_number", "?")
            page_end = meta.get("page_end", page_num)

            if source_name not in seen_sources and source_name in doc_cards:
                cards.append(doc_cards[source_name])
            seen_sources.add(source_name)

            text = h["text"]
            context_parts.append(f"[Chunk {i} | Source: {source_name} | Pages: {page_num}-{page_end}]\n{label_table_rows(text)}")
            sources.append({
                "source": source_name,
                "page": page_num,
                "page_end": page_end,
                "score": round(float(h.get("rerank_score", 0.0)), 3),
                "snippet": text[:260] + ("..." if len(text) > 260 else ""),
                "text": text,
            })

        yield json.dumps({"type": "sources", "sources": sources}) + "\n"

        context_str = "\n\n---\n\n".join(cards + context_parts)
        lang_rule = (
            "أجب باللغة العربية فقط."
            if any("\u0600" <= c <= "\u06FF" for c in question)
            else "Answer in English ONLY."
        )
        payload = {
            "model": OLLAMA_MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Context:\n{context_str}\n\nQuestion: {question}\n\n({lang_rule})"},
            ],
            "stream": True,
            "options": {
                "temperature": 0.0,
                "num_ctx": 8192,
                "num_batch": 512,
                "num_predict": 350,
                "repeat_penalty": 1.0,
            },
            "keep_alive": "30m",
        }

        first_token_logged = False
        try:
            with ollama_session.post(OLLAMA_CHAT_URL, json=payload, stream=True, timeout=120) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line.decode("utf-8"))
                    content = re.sub(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]+", "", chunk.get("message", {}).get("content", ""))
                    if content:
                        if not first_token_logged:
                            t2 = time.perf_counter()
                            print(
                                f"⏱️ [توقيت] الاسترجاع: {t1 - t0:.2f}ث | Ollama لأول كلمة: {t2 - t1:.2f}ث | "
                                f"الإجمالي حتى أول كلمة: {t2 - t0:.2f}ث"
                            )
                            first_token_logged = True
                        yield json.dumps({"type": "token", "content": content}) + "\n"
                    if chunk.get("done"):
                        if chunk.get("prompt_eval_count") is not None:
                            print(f"📊 [prompt_eval_count]: {chunk['prompt_eval_count']}")
                        break
        except Exception as e:
            yield json.dumps({"type": "token", "content": f"\n[خطأ في الاتصال بـ Ollama: {e}]"}) + "\n"

    return StreamingResponse(event_generator(), media_type="application/x-ndjson")


@app.post("/api/upload")
def upload_pdf(file: UploadFile = File(...)):
    filename = os.path.basename(file.filename or "")  # يمنع المسارات داخل اسم الملف
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="يُسمح فقط بملفات PDF.")

    file_path = os.path.join(UPLOAD_DIR, filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        pages = load_pdf(file_path)
        for p in pages:
            p["source"] = filename
        card = build_doc_card(filename, pages)  # قبل التنظيف
        for p in pages:
            p["text"] = clean_text(p["text"])

        chunks = chunk_pages(pages, chunk_size=1400, chunk_overlap=250)
        if not chunks:
            raise HTTPException(status_code=400, detail="لم يتم استخراج أي نص كافٍ من الملف.")

        texts = [c["text"] for c in chunks]
        embeddings = embedder.embed_documents(texts)  # قبل حذف القديم

        old_ids = store.collection.get(where={"source": filename}).get("ids", [])
        if old_ids:
            store.collection.delete(ids=old_ids)

        store.collection.add(
            ids=[c["chunk_id"] for c in chunks],
            documents=texts,
            metadatas=[
                {k: c[k] for k in ("source", "page_number", "page_end", "chunk_index", "section_type")}
                for c in chunks
            ],
            embeddings=embeddings,
        )
        doc_cards[filename] = card
        save_doc_cards(doc_cards)
        retriever._build_bm25_index()

        return {"status": "ok", "filename": filename, "chunks_added": len(chunks)}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"فشل فهرسة الملف: {e}")


@app.delete("/api/files/{filename}")
def delete_file(filename: str):
    filename = os.path.basename(filename)
    try:
        ids = store.collection.get(where={"source": filename}).get("ids", [])
        if ids:
            store.collection.delete(ids=ids)

        file_path = os.path.join(UPLOAD_DIR, filename)
        if os.path.isfile(file_path):
            os.remove(file_path)

        doc_cards.pop(filename, None)
        save_doc_cards(doc_cards)
        retriever._build_bm25_index()
        return {"status": "deleted", "filename": filename, "removed_chunks": len(ids)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"فشل حذف الملف: {e}")