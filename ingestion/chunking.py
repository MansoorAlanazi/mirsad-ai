from typing import List, Dict


def chunk_pages(
    pages_data: List[Dict],
    chunk_size: int = 800,
    chunk_overlap: int = 150
) -> List[Dict]:
    """
    تقسم نصوص الصفحات إلى مقاطع صغيرة (Chunks) مع الاحتفاظ باسم الملف ورقم الصفحة.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("يجب أن يكون chunk_overlap أقل من chunk_size")

    chunks = []
    step = chunk_size - chunk_overlap

    for page in pages_data:
        text = page["text"]
        page_number = page["page_number"]
        source = page["source"]

        # تقسيم نص الصفحة إلى مقاطع متداخلة
        start = 0
        chunk_index = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "chunk_id": f"{source}_p{page_number}_c{chunk_index}",
                    "text": chunk_text,
                    "source": source,
                    "page_number": page_number
                })
                chunk_index += 1

            start += step

    return chunks


if __name__ == "__main__":
    # اختبار سريع للتقسيم على نص افتراضي
    sample_pages = [
        {
            "source": "sample.pdf",
            "page_number": 1,
            "text": "الذكاء الاصطناعي وتوليد النصوص المعزز بالاسترجاع (RAG) " * 25
        }
    ]

    result = chunk_pages(sample_pages, chunk_size=300, chunk_overlap=50)
    print(f"تم تقسيم الصفحة إلى {len(result)} مقاطع (Chunks).\n")
    for c in result[:2]:
        print(f"ID: {c['chunk_id']} | المصدر: {c['source']} | صفحة: {c['page_number']}")
        print(f"الطول: {len(c['text'])} حرف")
        print(f"النص: {c['text'][:120]}...\n")