import re
from typing import Dict, List, Optional
import torch
from embeddings.embedding_model import EmbeddingModel
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from vectorstore.chroma_store import ChromaStore


class Retriever:
    """
    باحث هجين موحّد يجمع بين:
    1. البحث الدلالي (ChromaDB Vector Search)
    2. البحث بالكلمات المفتاحية (BM25)
    3. توسيع الاستعلام التلقائي (Query Expansion - 3 صياغات بديلة)
    4. إعادة الترتيب الدقيق (Reranker: BAAI/bge-reranker-v2-m3)
    """

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: ChromaStore,
        reranker_model: str = "BAAI/bge-reranker-v2-m3",
    ):
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self._build_bm25_index()

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"جاري تحميل نموذج الـ Reranker: {reranker_model} على ({device}) ...")
        self.reranker = CrossEncoder(reranker_model, device=device)
        print("تم تحميل الـ Reranker بنجاح!")

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r"\w+", text.lower())

    def _build_bm25_index(self) -> None:
        all_data = self.vector_store.collection.get(
            include=["documents", "metadatas"]
        )
        self.all_docs = []
        if all_data and all_data.get("ids"):
            for i in range(len(all_data["ids"])):
                self.all_docs.append({
                    "id": all_data["ids"][i],
                    "text": all_data["documents"][i],
                    "metadata": all_data["metadatas"][i],
                })

        if self.all_docs:
            tokenized_corpus = [self._tokenize(d["text"]) for d in self.all_docs]
            self.bm25 = BM25Okapi(tokenized_corpus)
        else:
            self.bm25 = None

    def _expand_query(self, query: str, llm) -> List[str]:
        """يولّد 3 صياغات بديلة للسؤال لإصابة المرادفات وأسماء الكيانات ومصادر البيانات."""
        system_prompt = (
            "You are a precision search query optimizer for a document RAG system. "
            "Given a user question (in Arabic or English), output EXACTLY 3 short alternative search queries in English. "
            "Cover: (1) direct keywords & synonyms, "
            "(2) likely entity/tool/platform/source phrasing used in research papers (e.g., 'data were sourced from', 'libraries used', 'methods'), "
            "(3) alternative phrasing that might appear in appendices, tables, or acknowledgements. "
            "Do NOT explain anything. Output one query per line."
        )
        user_prompt = f"User question: {query}"
        try:
            raw = llm.generate(user_prompt, system_prompt).strip()
            lines = [
                re.sub(r"^[\d\-\*\.\s]+", "", line).strip()
                for line in raw.splitlines()
                if line.strip()
            ]
            return [q for q in lines[:3] if q]
        except Exception:
            return []

    def _search_single_query(self, query: str, effective_k: int) -> List[Dict]:
        """ينفذ بحثاً هجيناً (Vector + BM25) لاستعلام واحد."""
        query_vector = self.embedding_model.embed_query(query)
        vector_hits = self.vector_store.search(
            query_embedding=query_vector,
            top_k=effective_k,
            section_filter=None,
        )

        bm25_hits = []
        if self.bm25:
            tokenized_query = self._tokenize(query)
            scores = self.bm25.get_scores(tokenized_query)
            top_indices = sorted(
                range(len(scores)), key=lambda i: scores[i], reverse=True
            )[:effective_k]
            for idx in top_indices:
                if scores[idx] > 0:
                    bm25_hits.append(self.all_docs[idx])

        results = list(vector_hits)
        seen_ids = {h["id"] for h in vector_hits}
        for hit in bm25_hits:
            if hit["id"] not in seen_ids:
                hit_copy = dict(hit)
                hit_copy["distance"] = 0.0
                results.append(hit_copy)
                seen_ids.add(hit["id"])
        return results

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        candidate_k: int = 80,
        use_query_expansion: bool = True,
        llm: Optional[object] = None,
    ) -> List[Dict]:
        if not self.all_docs:
            return []

        effective_k = min(candidate_k, len(self.all_docs))

        queries = [query]
        if use_query_expansion and llm is not None:
            extra_queries = self._expand_query(query, llm)
            queries.extend(extra_queries)

        # دمج المرشحين من كل الاستعلامات بدون تكرار
        candidates_map: Dict[str, Dict] = {}
        for q in queries:
            hits = self._search_single_query(q, effective_k)
            for hit in hits:
                if hit["id"] not in candidates_map:
                    candidates_map[hit["id"]] = hit

        candidates = list(candidates_map.values())
        if not candidates:
            return []

        # تقييم كل مقطع بأعلى درجة يحققها مع السؤال الأصلي أو الاستعلامات البديلة
        best_scores = [-999.0] * len(candidates)
        for q in queries:
            pairs = [[q, doc["text"]] for doc in candidates]
            scores = self.reranker.predict(pairs, batch_size=32)
            for idx, s in enumerate(scores):
                if float(s) > best_scores[idx]:
                    best_scores[idx] = float(s)

        for doc, score in zip(candidates, best_scores):
            doc["rerank_score"] = score

        ranked_docs = sorted(
            candidates, key=lambda d: d["rerank_score"], reverse=True
        )[:top_k]
        return ranked_docs