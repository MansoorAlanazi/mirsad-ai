from typing import List, Dict


SYSTEM_PROMPT = """You are Mirsad AI, a precise scientific and document analysis assistant.
Follow these strict rules when answering:
1. Answer ONLY using facts explicitly present in the provided Context. If the answer is not in the context, say clearly that the document does not mention it.
2. Authors, DOI and publication dates: use the "Document:" information at the top of the Context when present. Authors are the personal names directly below the paper title.
3. Tables: each table starts with its caption, followed by its rows. Take values only from the table whose caption matches the subject of the question. Copy numbers exactly, including minus signs.
4. Keep answers accurate, concise, and in the exact language requested (Arabic or English). Never include Chinese characters or Chinese punctuation.
5. Cite the source filename and page number when helpful.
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