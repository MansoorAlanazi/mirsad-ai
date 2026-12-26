import re
from typing import Dict, List

CAPTION = re.compile(r"^\s*(?:Table|جدول|الجدول)\s*\d+\s*[.:|]", re.I)


def _size(unit):
    return sum(len(t) + 1 for t, _ in unit)


def _is_table_row(text):
    # تذييل الصفحة "| https://doi..." يبدأ بـ | لكنه ليس صف جدول
    return text.startswith("|") and text.endswith("|")


def _units(lines):
    """يعيد (هل هو جدول، الأسطر). كل جدول مع عنوانه وحدة مستقلة."""
    i, n = 0, len(lines)
    while i < n:
        j = i + 1 if CAPTION.match(lines[i][0]) else i
        k = j
        while k < n and _is_table_row(lines[k][0]) and not (k > j + 1 and lines[k + 1:k + 2] and lines[k + 1][0].startswith("| ---")):
            k += 1
        if k > j:
            yield True, lines[i:k]
            i = k
        else:
            yield False, [lines[i]]
            i += 1


def chunk_pages(pages: List[Dict], chunk_size: int = 1400, chunk_overlap: int = 250) -> List[Dict]:
    docs: Dict[str, list] = {}
    for idx, page in enumerate(pages):
        num = page.get("page_number", idx + 1)
        lines = docs.setdefault(page.get("source", "document.pdf"), [])
        lines += [(l.strip(), num) for l in (page.get("text") or "").splitlines() if l.strip()]

    chunks: List[Dict] = []

    def emit(source, units):
        lines = [line for u in units for line in u]
        chunks.append({
            "chunk_id": f"{source}_c{len(chunks)}",
            "source": source,
            "page_number": lines[0][1],
            "page_end": lines[-1][1],
            "chunk_index": len(chunks),
            "section_type": "content",
            "text": "\n".join(t for t, _ in lines),
        })

    for source, lines in docs.items():
        current, size = [], 0
        for is_table, unit in _units(lines):
            if is_table:  # مقطع خاص بالجدول، بدون قطع النص المحيط
                emit(source, [unit])
                continue
            if current and size + _size(unit) > chunk_size:
                emit(source, current)
                tail, n = [], 0
                for u in reversed(current):
                    if n + _size(u) > chunk_overlap:
                        break
                    tail.insert(0, u)
                    n += _size(u)
                current, size = tail, n
            current.append(unit)
            size += _size(unit)
        if current:
            emit(source, current)
    return chunks