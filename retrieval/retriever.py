import re
from typing import Dict, List, Optional

import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from embeddings.embedding_model import EmbeddingModel
from vectorstore.chroma_store import ChromaStore

MAX_PER_PAGE = 3  # الجداول صارت مقاطع مستقلة، وقد تحوي الصفحة عدة جداول


class Retriever:
    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: ChromaStore,
        reranker_model: str = "BAAI/bge-reranker-v2-m3",  # متعدد اللغات؛ للرجوع: BAAI/bge-reranker-base
    ):
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.multilingual = "v2-m3" in reranker_model
        self.doc_lang = "en"
        self._build_bm25_index()

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model_kwargs = {"torch_dtype": torch.float16} if device == "cuda" else {}
        self.reranker = CrossEncoder(
            reranker_model, device=device, max_length=1024 if self.multilingual else 512, model_kwargs=model_kwargs
        )

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r"[a-z0-9]+(?:[./_-][a-z0-9]+)*|[\u0600-\u06FF]+", text.lower())

    def _is_arabic(self, text: str) -> bool:
        arabic = sum(1 for ch in text if "\u0600" <= ch <= "\u06FF")
        return arabic > max(2, len(text) * 0.15)

    def _is_boilerplate(self, text: str) -> bool:
        lower = text.lower()
        markers = ("competing interests", "creative commons licence", "creative commons license",
                   "reprints and permissions", "publisher-authenticated")
        return any(m in lower for m in markers)

    def _build_bm25_index(self) -> None:
        data = self.vector_store.collection.get(include=["documents", "metadatas"])
        self.all_docs = []
        for i, doc_id in enumerate((data or {}).get("ids") or []):
            meta = dict(data["metadatas"][i] or {})
            meta.setdefault("chunk_index", i)
            self.all_docs.append({"id": doc_id, "text": data["documents"][i], "metadata": meta})

        self.by_source_order: Dict[str, List[Dict]] = {}
        for doc in self.all_docs:
            src = doc["metadata"].get("source", "document.pdf")
            self.by_source_order.setdefault(src, []).append(doc)
        for docs in self.by_source_order.values():
            docs.sort(key=lambda d: d["metadata"].get("chunk_index", 0))

        if self.all_docs:
            sample = " ".join(d["text"] for d in self.all_docs[:5])
            self.doc_lang = "ar" if self._is_arabic(sample) else "en"
            self.bm25 = BM25Okapi([self._tokenize(d["text"]) for d in self.all_docs])
        else:
            self.bm25 = None

    def _search(self, query: str, k: int) -> List[Dict]:
        vector_hits = self.vector_store.search(
            query_embedding=self.embedding_model.embed_query(query), top_k=k, section_filter=None
        )
        # BM25 يعمل لكل اللغات: عدم التطابق يعطي صفراً ويُستبعد (مهم عند وجود ملفات بلغتين)
        if self.bm25 is None:
            return vector_hits

        scores = self.bm25.get_scores(self._tokenize(query))
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        bm25_hits = [self.all_docs[i] for i in top if scores[i] > 0]

        rrf: Dict[str, float] = {}
        doc_map: Dict[str, Dict] = {}
        for hits in (vector_hits, bm25_hits):
            for rank, hit in enumerate(hits):
                doc_map.setdefault(hit["id"], dict(hit))
                rrf[hit["id"]] = rrf.get(hit["id"], 0.0) + 1.0 / (60 + rank + 1)
        return [doc_map[i] for i in sorted(rrf, key=rrf.get, reverse=True)[:k]]

    def _expand_neighbors(self, selected: List[Dict], max_extra: int = 1) -> List[Dict]:
        ids = {d["id"] for d in selected}
        extras: List[Dict] = []
        for doc in selected[:2]:
            order = self.by_source_order.get(doc["metadata"].get("source", "document.pdf"), [])
            pos = next((i for i, d in enumerate(order) if d["id"] == doc["id"]), None)
            if pos is None:
                continue
            for n in (pos + 1, pos - 1):
                if len(extras) < max_extra and 0 <= n < len(order) and order[n]["id"] not in ids:
                    extras.append({**order[n], "rerank_score": doc["rerank_score"] - 0.05})
                    ids.add(order[n]["id"])
        return sorted(selected + extras, key=lambda d: (d["metadata"].get("source", ""),
                                                        d["metadata"].get("chunk_index", 0)))

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        candidate_k: int = 24,
        use_query_expansion: bool = False,
        llm: Optional[object] = None,
    ) -> List[Dict]:
        if not self.all_docs:
            return []
        candidates = self._search(query, min(candidate_k, len(self.all_docs)))
        if not candidates:
            return []

        query_lang = "ar" if self._is_arabic(query) else "en"
        asks_meta = any(k in query.lower() for k in
                        ("reference", "citation", "license", "licence", "مرجع", "ترخيص"))

        if query_lang != self.doc_lang and not self.multilingual:
            scores = [max(0.0, 1.0 - float(d.get("distance", 1.0))) for d in candidates]
        else:
            with torch.inference_mode():
                scores = self.reranker.predict([[query, d["text"]] for d in candidates], batch_size=16)

        for doc, score in zip(candidates, scores):
            penalty = 0.08 if not asks_meta and self._is_boilerplate(doc["text"]) else 0.0
            doc["rerank_score"] = float(score) - penalty

        counts: Dict[tuple, int] = {}
        selected: List[Dict] = []
        for doc in sorted(candidates, key=lambda d: d["rerank_score"], reverse=True):
            key = (doc["metadata"].get("source"), doc["metadata"].get("page_number", -1))
            if counts.get(key, 0) < MAX_PER_PAGE:
                selected.append(doc)
                counts[key] = counts.get(key, 0) + 1
            if len(selected) >= top_k:
                break

        return self._expand_neighbors(selected)