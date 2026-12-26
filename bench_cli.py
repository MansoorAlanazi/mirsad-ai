import json
import time
import requests

from embeddings.embedding_model import EmbeddingModel
from vectorstore.chroma_store import ChromaStore
from retrieval.retriever import Retriever
from generation.prompt_templates import SYSTEM_PROMPT

OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"
OLLAMA_MODEL = "qwen2.5:7b"
session = requests.Session()

print("⏳ جاري تحميل النماذج...")
embedder = EmbeddingModel()
store = ChromaStore(persist_dir="data/chroma_db", collection_name="mirsad_docs")
retriever = Retriever(embedder, store)

# إحماء Ollama
session.post(
    OLLAMA_CHAT_URL,
    json={
        "model": OLLAMA_MODEL,
        "messages": [{"role": "user", "content": "hi"}],
        "stream": False,
        "options": {"num_predict": 1, "num_ctx": 2048},
        "keep_alive": "30m",
    },
    timeout=30,
)
print(f"✅ جاهز! النموذج: {OLLAMA_MODEL} (اكتب exit للخروج)\n")

while True:
    question = input("❓ سؤالك: ").strip()
    if not question:
        continue
    if question.lower() in ("exit", "quit", "خروج"):
        break

    t0 = time.perf_counter()
    hits = retriever.retrieve(
        question,
        top_k=3,
        candidate_k=12,
        use_query_expansion=False,
        llm=None,
    )
    t1 = time.perf_counter()

    context_parts = []
    for i, h in enumerate(hits, start=1):
        meta = h.get("metadata", {})
        source_name = meta.get("source", "document.pdf")
        page_num = meta.get("page_number", "?")
        chunk_text = h["text"][:650]
        context_parts.append(f"[Chunk {i} | Source: {source_name} | Page: {page_num}]\n{chunk_text}")

    context_str = "\n\n---\n\n".join(context_parts)
    user_prompt = f"Context:\n{context_str}\n\nQuestion: {question}"

    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "stream": True,
        "options": {
            "temperature": 0.0,
            "num_ctx": 2048,
            "num_batch": 512,
            "repeat_penalty": 1.05,
        },
        "keep_alive": "30m",
    }

    print("\n🤖 الإجابة: ", end="", flush=True)
    first_token_time = None
    last_stats = {}

    with session.post(OLLAMA_CHAT_URL, json=payload, stream=True, timeout=120) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            chunk = json.loads(line.decode("utf-8"))
            content = chunk.get("message", {}).get("content", "")
            if content:
                if first_token_time is None:
                    first_token_time = time.perf_counter()
                print(content, end="", flush=True)
            if chunk.get("done"):
                last_stats = chunk
                break

    t_end = time.perf_counter()
    ret_s = t1 - t0
    ttft_ollama = (first_token_time - t1) if first_token_time else 0.0
    ttft_total = (first_token_time - t0) if first_token_time else (t_end - t0)
    total_s = t_end - t0

    load_s = last_stats.get("load_duration", 0) / 1e9
    prompt_s = last_stats.get("prompt_eval_duration", 0) / 1e9
    eval_s = last_stats.get("eval_duration", 0) / 1e9
    prompt_toks = last_stats.get("prompt_eval_count", 0)
    eval_toks = last_stats.get("eval_count", 0)
    tok_per_s = (eval_toks / eval_s) if eval_s > 0 else 0.0

    print("\n" + "─" * 55)
    print(f"⏱️  الاسترجاع والـ Reranker : {ret_s:.2f}ث")
    print(f"⏱️  Ollama لأول كلمة      : {ttft_ollama:.2f}ث")
    print(f"⏱️  الإجمالي لأول كلمة    : {ttft_total:.2f}ث")
    print(f"⏱️  الإجمالي الكلي        : {total_s:.2f}ث")
    print(f"📊 تفصيل Ollama الداخلي   : تحميل={load_s:.2f}ث | معالجة Prompt={prompt_s:.2f}ث ({prompt_toks} توكن) | توليد={eval_s:.2f}ث ({eval_toks} توكن | {tok_per_s:.1f} tok/s)")
    print("─" * 55 + "\n")