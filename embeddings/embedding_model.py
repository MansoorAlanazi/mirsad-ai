from typing import List
from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    """
    مسؤول عن تحميل نموذج الـ Embedding وتحويل النصوص والأسئلة إلى متجهات رقمية.
    يعمل بـ intfloat/multilingual-e5-base على CPU لسرعة عالية وتوفير مساحة VRAM لـ Ollama والـ Reranker.
    """

    def __init__(self, model_name: str = "intfloat/multilingual-e5-base"):
        device = "cpu"
        print(f"جاري تحميل نموذج الـ Embedding: {model_name} على ({device}) ...")
        self.model = SentenceTransformer(model_name, device=device)
        print("تم تحميل النموذج بنجاح!")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        تحويل مقاطع المستندات (Chunks) إلى متجهات رقمية.
        نضيف 'passage: ' لأن نموذج E5 يعطي دقة أعلى بهذه الطريقة.
        """
        prefixed_texts = [f"passage: {text}" for text in texts]
        embeddings = self.model.encode(prefixed_texts, normalize_embeddings=True)
        return embeddings.tolist()

    def embed_query(self, query: str) -> List[float]:
        """
        تحويل سؤال المستخدم إلى متجه رقمي.
        نضيف 'query: ' لتمييز السؤال عن المستندات.
        """
        embedding = self.model.encode(f"query: {query}", normalize_embeddings=True)
        return embedding.tolist()


if __name__ == "__main__":
    # اختبار سريع للتأكد من عمل النموذج ودعمه للعربية والإنجليزية
    embedder = EmbeddingModel()

    docs = [
        "تكلفة المشروع الإجمالية بلغت 50 ألف ريال.",
        "الذكاء الاصطناعي يعتمد على البيانات والتعلم الآلي."
    ]
    query_en = "How much did the project cost?"

    doc_vectors = embedder.embed_documents(docs)
    query_vector = embedder.embed_query(query_en)

    print(f"\nطول المتجه الرقمي (Dimensions): {len(query_vector)}")
    print(f"عدد المستندات المحولة: {len(doc_vectors)}")

    # حساب التشابه البسيط (Dot Product لأن المتجهات Normalized)
    import numpy as np
    for i, vec in enumerate(doc_vectors):
        similarity = np.dot(query_vector, vec)
        print(f"نسبة التشابه مع المستند {i + 1}: {similarity:.4f} | النص: {docs[i]}")