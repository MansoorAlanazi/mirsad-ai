import chromadb
from typing import List, Dict, Optional


class ChromaStore:
    """
    يدير حفظ واسترجاع المقاطع النصية والمتجهات الرقمية في قاعدة بيانات ChromaDB محلية.
    """

    def __init__(self, persist_dir: str = "data/chroma_db", collection_name: str = "mirsad_docs"):
        # PersistentClient يحفظ البيانات على القرص الصلب فلا تضيع عند إغلاق البرنامج
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}  # استخدام Cosine Similarity لقياس التشابه
        )

    def add_chunks(self, chunks: List[Dict], embeddings: List[List[float]]) -> None:
        """
        يضيف مقاطع النصوص مع متجهاتها الرقمية ومعلومات المصدر ونوع القسم إلى قاعدة البيانات.
        """
        if not chunks:
            return

        ids = [chunk["chunk_id"] for chunk in chunks]
        documents = [chunk["text"] for chunk in chunks]
        metadatas = [
            {
                "source": chunk["source"],
                "page_number": chunk["page_number"],
                "section_type": chunk.get("section_type", "content")
            }
            for chunk in chunks
        ]

        # upsert: يضيف الجديد ويحدث الموجود لو كان نفس الـ ID (يمنع التكرار)
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )
        print(f"تم حفظ {len(chunks)} مقطع في قاعدة البيانات ChromaDB بنجاح.")

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 3,
        section_filter: Optional[str] = None
    ) -> List[Dict]:
        """
        يبحث عن أقرب top_k مقاطع لسؤال المستخدم بناءً على متجه السؤال،
        مع إمكانية الفلترة حسب نوع القسم (content أو references).
        """
        query_kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": top_k
        }
        if section_filter:
            query_kwargs["where"] = {"section_type": section_filter}

        results = self.collection.query(**query_kwargs)

        formatted_results = []
        if results and results["documents"] and results["documents"][0]:
            for i in range(len(results["documents"][0])):
                formatted_results.append({
                    "id": results["ids"][0][i],
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "distance": results["distances"][0][i]
                })

        return formatted_results

    def count(self) -> int:
        """يعيد إجمالي عدد المقاطع المخزنة حالياً."""
        return self.collection.count()


if __name__ == "__main__":
    # اختبار سريع للتخزين والاسترجاع مع الفلترة
    store = ChromaStore(persist_dir="data/test_chroma_db", collection_name="test_col")

    sample_chunks = [
        {
            "chunk_id": "test_p1_c0",
            "text": "تكلفة المشروع الإجمالية 50 ألف ريال.",
            "source": "report.pdf",
            "page_number": 1,
            "section_type": "content"
        },
        {
            "chunk_id": "test_p2_c0",
            "text": "مدة التنفيذ المتوقعة هي 6 أشهر.",
            "source": "report.pdf",
            "page_number": 2,
            "section_type": "references"
        }
    ]
    # متجهات وهمية بسيطة للاختبار السريع فقط
    fake_embeddings = [[0.1, 0.2, 0.3], [0.9, 0.8, 0.7]]

    store.add_chunks(sample_chunks, fake_embeddings)
    print(f"إجمالي المقاطع في قاعدة الاختبار: {store.count()}")

    results = store.search(query_embedding=[0.1, 0.2, 0.29], top_k=1, section_filter="content")
    print("\nأقرب نتيجة مسترجعة (مع فلتر content):")
    print(results[0])