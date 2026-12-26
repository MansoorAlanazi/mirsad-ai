from typing import Dict, List, Optional
import chromadb
from chromadb.config import Settings


class ChromaStore:
    def __init__(self, persist_dir: str = "data/chroma_db", collection_name: str = "mirsad_docs"):
        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def add_chunks(self, chunks: List[Dict], embeddings: List[List[float]]) -> None:
        if not chunks:
            return
        ids = [c["chunk_id"] for c in chunks]
        documents = [c["text"] for c in chunks]
        metadatas = [
            {
                "source": c["source"],
                "page_number": c["page_number"],
                "page_end": c.get("page_end", c["page_number"]),
                "chunk_index": c.get("chunk_index", i),
                "section_type": c.get("section_type", "content"),
            }
            for i, c in enumerate(chunks)
        ]
        self.collection.add(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 10,
        section_filter: Optional[str] = None,
    ) -> List[Dict]:
        where = {"section_type": section_filter} if section_filter else None
        res = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        hits: List[Dict] = []
        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        for i in range(len(ids)):
            meta = dict(metas[i] or {})
            meta.setdefault("page_end", meta.get("page_number"))
            hits.append({
                "id": ids[i],
                "text": docs[i],
                "metadata": meta,
                "distance": dists[i] if i < len(dists) else 1.0,
            })
        return hits