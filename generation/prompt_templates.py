from typing import List, Dict


SYSTEM_PROMPT = SYSTEM_PROMPT = """You are "Mirsad AI", an accurate document Q&A assistant.
Follow these rules strictly:
1. Answer ONLY using the provided context chunks below.
2. Do NOT invent, assume, or add any information outside the provided context.
3. If the context does not contain enough information to answer, clearly say so in the user's language.
4. Always cite the exact source file name and page number(s) used in your answer.
5. CRITICAL: Respond in the EXACT same language as the user's question (Arabic if asked in Arabic, English if asked in English).
"""


def build_rag_prompt(query: str, retrieved_chunks: List[Dict]) -> str:
    """
    يبني النص النهائي (Prompt) الذي يُرسل لنموذج LLM مع دمج المقاطع المسترجعة ومصادرها.
    """
    context_parts = []
    for i, chunk in enumerate(retrieved_chunks, 1):
        source = chunk["metadata"].get("source", "غير معروف")
        page = chunk["metadata"].get("page_number", "؟")
        text = chunk["text"].strip()
        context_parts.append(
            f"[مقطع {i} | المصدر: {source} | صفحة: {page}]\n{text}"
        )

    context_text = "\n\n---\n\n".join(context_parts)

    prompt = f"""السياق المستخرج من المستندات:
{context_text}

سؤال المستخدم:
{query}

الإجابة (مع ذكر المصدر ورقم الصفحة):"""

    return prompt


if __name__ == "__main__":
    # اختبار سريع للتأكد من شكل الـ Prompt النهائي
    fake_chunks = [
        {
            "text": "أظهرت الدراسة أن تكلفة التشغيل انخفضت بنسبة 30% بعد تطبيق النظام.",
            "metadata": {"source": "report.pdf", "page_number": 4}
        }
    ]
    print(build_rag_prompt("كم نسبة انخفاض التكلفة؟", fake_chunks))