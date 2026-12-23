import re
from typing import List, Dict


def _split_text_smart(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    """
    يقسم النص بذكاء على حدود الفقرات ثم الأسطر ثم الجمل دون قص الكلمات أو الجمل قدر الإمكان.
    """
    # تقسيم أولي إلى فقرات أو أسطر
    units = [u.strip() for u in re.split(r"\n{2,}|\n", text) if u.strip()]

    # إذا كانت فقرة واحدة أطول من chunk_size نقسمها على نهايات الجمل
    refined_units = []
    for unit in units:
        if len(unit) <= chunk_size:
            refined_units.append(unit)
        else:
            sentences = re.split(r"(?<=[.!?؟])\s+", unit)
            refined_units.extend([s.strip() for s in sentences if s.strip()])

    chunks = []
    current_chunk: List[str] = []
    current_len = 0

    for unit in refined_units:
        unit_len = len(unit)
        if current_len + unit_len + 1 > chunk_size and current_chunk:
            chunk_text = "\n".join(current_chunk).strip()
            if chunk_text:
                chunks.append(chunk_text)

            # بناء الـ overlap من آخر جمل/فقرات في المقطع السابق
            overlap_units: List[str] = []
            overlap_len = 0
            for prev_unit in reversed(current_chunk):
                if overlap_len + len(prev_unit) > chunk_overlap and overlap_units:
                    break
                overlap_units.insert(0, prev_unit)
                overlap_len += len(prev_unit) + 1

            current_chunk = overlap_units
            current_len = overlap_len

        current_chunk.append(unit)
        current_len += unit_len + 1

    if current_chunk:
        last_chunk = "\n".join(current_chunk).strip()
        if last_chunk:
            chunks.append(last_chunk)

    return chunks


def chunk_pages(
    pages_data: List[Dict],
    chunk_size: int = 1000,
    chunk_overlap: int = 150
) -> List[Dict]:
    """
    تقسم نصوص الصفحات بذكاء إلى مقاطع مترابطة مع الاحتفاظ بالمصدر ورقم الصفحة ونوع القسم.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("يجب أن يكون chunk_overlap أقل من chunk_size")

    chunks = []
    for page in pages_data:
        text = page["text"]
        page_number = page["page_number"]
        source = page["source"]
        section_type = page.get("section_type", "content")

        page_chunks = _split_text_smart(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for chunk_index, chunk_text in enumerate(page_chunks):
            if len(chunk_text) >= 120:
                chunks.append({
                    "chunk_id": f"{source}_p{page_number}_c{chunk_index}",
                    "text": chunk_text,
                    "source": source,
                    "page_number": page_number,
                    "section_type": section_type
                })

    return chunks