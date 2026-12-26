"""يبين أي سؤال تضيع أدلته قبل الـ Reranker عند كل قيمة CANDIDATE_K. شغّله والخادم متوقف."""
import json
import sys

from embeddings.embedding_model import EmbeddingModel
from retrieval.retriever import Retriever
from test_mirsad_full import Q, has, norm
from vectorstore.chroma_store import ChromaStore

sys.stdout.reconfigure(encoding="utf-8")
store = ChromaStore(persist_dir="data/chroma_db", collection_name="mirsad_docs")
retriever = Retriever(EmbeddingModel(), store)
with open("data/doc_cards.json", encoding="utf-8") as f:
    card = norm(" ".join(json.load(f).values()))

for k in (16, 17, 18, 19, 20, 24):
    lost = []
    for i, (_, question, _, evidence) in enumerate(Q, 1):
        if not evidence:
            continue
        found = [norm(d["text"]) for d in retriever._search(question, k)] + [card]
        if not all(any(has(t, e) for t in found) for e in evidence):
            lost.append(i)
    print(f"CANDIDATE_K={k}: أسئلة ناقصة الدليل {lost}")