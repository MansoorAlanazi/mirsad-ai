from typing import Dict, List
from embeddings.embedding_model import EmbeddingModel
from vectorstore.chroma_store import ChromaStore
from retrieval.retriever import Retriever
from generation.llm import LocalLLM
from generation.prompt_templates import build_rag_prompt


class RAGPipeline:
    """
    الخط الكامل لنظام مرصاد (RAG):
    يستقبل سؤال المستخدم -> يسترجع المقاطع -> يبني الـ Prompt -> يولّد الإجابة مع المصادر.
    """

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: ChromaStore,
        llm: LocalLLM,
        top_k: int = 8
    ):
        self.retriever = Retriever(embedding_model, vector_store)
        self.llm = llm
        self.top_k = top_k

    def ask(self, query: str) -> Dict:
        """
        ينفذ دورة السؤال والإجابة كاملة ويعيد الإجابة مع قائمة المصادر المسترجعة.
        """
        # 1. استرجاع أكثر المقاطع صلة بالسؤال
        retrieved_chunks = self.retriever.retrieve(query, top_k=self.top_k)

        if not retrieved_chunks:
            return {
                "answer": "لا توجد مستندات مخزنة في قاعدة المعرفة حالياً.",
                "sources": []
            }

        # 2. بناء الـ Prompt النهائي
        prompt = build_rag_prompt(query, retrieved_chunks)

        # 3. توليد الإجابة من النموذج المحلي
        answer = self.llm.generate(prompt)

        return {
            "answer": answer,
            "sources": retrieved_chunks
        }


if __name__ == "__main__":
    # اختبار عملي متكامل على قاعدة البيانات المحفوظة مسبقاً (sample.pdf)
    embedder = EmbeddingModel()
    store = ChromaStore(persist_dir="data/chroma_db", collection_name="mirsad_docs")
    llm = LocalLLM()

    pipeline = RAGPipeline(embedder, store, llm, top_k=8)

    print(f"\nإجمالي المقاطع الجاهزة للبحث في قاعدة المعرفة: {store.count()}")
    print("اكتب سؤالك (أو 'exit' للخروج):")

    while True:
        question = input("\nسؤالك: ").strip()
        if question.lower() in ["exit", "quit", "خروج"]:
            break
        if not question:
            continue

        print("جاري البحث وتوليد الإجابة...")
        result = pipeline.ask(question)

        print("\n--- إجابة مرصاد ---")
        print(result["answer"])

        print("\n--- المصادر المسترجعة ---")
        for i, src in enumerate(result["sources"], 1):
            meta = src["metadata"]
            print(f"{i}. {meta['source']} | صفحة {meta['page_number']} | مسافة: {src['distance']:.4f}")