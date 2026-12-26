import re
from pathlib import Path
from typing import Dict, List

import fitz  # PyMuPDF

_OCR_READER = None


def _get_ocr_reader():
    """تحميل EasyOCR مرة واحدة وعند الحاجة فقط."""
    global _OCR_READER
    if _OCR_READER is None:
        import easyocr
        import torch
        _OCR_READER = easyocr.Reader(["ar", "en"], gpu=torch.cuda.is_available())
    return _OCR_READER


def _ocr_page(page, dpi: int = 300) -> str:
    pix = page.get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72), alpha=False)
    results = _get_ocr_reader().readtext(pix.tobytes("png"), detail=0, paragraph=True)
    return "\n".join(str(r).strip() for r in results if str(r).strip())


CAPTION = re.compile(r"^\s*(?:Table|جدول|الجدول)\s*\d+\s*[.:|]", re.I)


_ALEFS = "اأإآ"
_AR_DIGITS = "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹"


def _fix_arabic(chars) -> str:
    """يصلح خطأين في قراءة العربي: "لا" المعكوسة والأرقام العربية المعكوسة."""
    # 1) الألف في رباط "لا" تأتي بعرض صفر قبل اللام
    i = 0
    while i < len(chars) - 1:
        a, b = chars[i], chars[i + 1]
        if a["c"] in _ALEFS and a["bbox"][2] - a["bbox"][0] < 0.1 and b["c"] == "ل":
            chars[i], chars[i + 1] = b, a
            i += 1
        i += 1
    # 2) الأرقام تُكتب من اليسار لليمين، فنرتبها حسب موقعها
    i = 0
    while i < len(chars):
        j = i
        while j < len(chars) and (chars[j]["c"] in _AR_DIGITS or
                                  (j > i and chars[j]["c"] in "٫٬.," and j + 1 < len(chars)
                                   and chars[j + 1]["c"] in _AR_DIGITS)):
            j += 1
        if j - i > 1:
            chars[i:j] = sorted(chars[i:j], key=lambda c: c["bbox"][0])
        i = max(j, i + 1)
    return "".join(c["c"] for c in chars)


def _blocks(page, clip=None):
    """مثل get_text("blocks") لكن مع إصلاح العربي: قائمة (المستطيل، النص)."""
    data = page.get_text("rawdict", clip=clip, flags=fitz.TEXTFLAGS_TEXT)
    out = []
    for block in data["blocks"]:
        text, previous = "", None
        for l in block.get("lines", []):
            line = _fix_arabic([c for s in l["spans"] for c in s["chars"]])
            # علامة الترقيم في السطر العربي تظهر أوله بدل آخره
            line = re.sub(r"^\s*([.:،])\s*([\u0621-\u064A].*)$", r"\2\1", line)
            box = fitz.Rect(l["bbox"])
            # في العربي قد ينقسم السطر المرئي الواحد عند الأرقام، فنعيد وصله
            same_row = (previous is not None and re.search(r"[\u0600-\u06FF]", text + line)
                        and min(box.y1, previous.y1) - max(box.y0, previous.y0) > 0.5 * box.height)
            text += (" " if same_row else "\n" if previous is not None else "") + line
            previous = box
        text = text.strip()
        if text:
            out.append((fitz.Rect(block["bbox"]), text))
    return out


def _text(page, clip=None) -> str:
    return "\n".join(text for _, text in _blocks(page, clip))


def _table_to_markdown(page, tbl) -> str:
    # نقرأ كل خلية من الصفحة مباشرة؛ extract() يشوّه بعض الأحرف (fibers -> fbi ers)
    rows = [
        [" ".join(_text(page, fitz.Rect(c)).split()).replace("|", "/") if c else ""
         for c in row.cells]
        for row in tbl.rows
    ]
    rows = [r for r in rows if any(r)]
    if len(rows) < 2 or len(rows[0]) < 2:
        return ""
    lines = ["| " + " | ".join(r) + " |" for r in rows]
    lines.insert(1, "| " + " | ".join(["---"] * len(rows[0])) + " |")
    return "\n".join(lines)


def _extract_page_clean(page) -> str:
    try:
        found = page.find_tables().tables
    except Exception as e:
        print(f"find_tables failed on page {page.number + 1}: {e}")
        found = []

    tables = [(fitz.Rect(t.bbox), _table_to_markdown(page, t)) for t in found]
    tables = [t for t in tables if t[1]]
    if not tables:
        return _text(page)

    items = []
    for rect, text in sorted(_blocks(page), key=lambda x: (x[0].y1, x[0].x0)):
        center = fitz.Point((rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2)
        if not any(t.contains(center) for t, _ in tables):
            items.append((rect, text))

    # ربط كل جدول بأقرب عنوان (تحته أو فوقه)
    pairs = []
    for ti, (t, _) in enumerate(tables):
        for bi, (r, text) in enumerate(items):
            if CAPTION.match(text):
                gap = r.y0 - t.y1 if r.y0 >= t.y1 - 2 else t.y0 - r.y1
                if -2 <= gap <= 60:
                    pairs.append((gap, ti, bi))
    captions, used = {}, set()
    for _, ti, bi in sorted(pairs):
        if ti not in captions and bi not in used:
            captions[ti] = bi
            used.add(bi)

    out = [(r.y0, text) for i, (r, text) in enumerate(items) if i not in used]
    for ti, (t, md) in enumerate(tables):
        caption = " ".join(items[captions[ti]][1].split()) + "\n" if ti in captions else ""
        out.append((t.y0, caption + md))
    out.sort(key=lambda x: x[0])
    return "\n\n".join(text for _, text in out).strip()


def _ocr_text_images(page) -> str:
    """يقرأ الأسطر المحفوظة كصور داخل صفحة نصية (مثل تاريخ النشر)."""
    found = []
    for info in page.get_image_info():
        r = fitz.Rect(info["bbox"])
        if r.height <= 40 and r.width >= 80 and r.width >= 3 * r.height:
            try:
                pix = page.get_pixmap(matrix=fitz.Matrix(300 / 72, 300 / 72),
                                      clip=r + (-2, -2, 2, 2), alpha=False)
                found += _get_ocr_reader().readtext(pix.tobytes("png"), detail=0, paragraph=True)
            except Exception as e:
                print(f"image OCR failed on page {page.number + 1}: {e}")
    return "\n".join(found)


def load_pdf(pdf_path: str, ocr_threshold: int = 50) -> List[Dict]:
    path = Path(pdf_path)
    pages: List[Dict] = []
    with fitz.open(str(path)) as doc:
        for i, page in enumerate(doc):
            raw = page.get_text("text").strip()
            if len(raw) < ocr_threshold:
                print(f"OCR: page {i + 1} of {path.name}")
                try:
                    text = _ocr_page(page) or raw
                except Exception as e:
                    print(f"OCR failed on page {i + 1}: {e}")
                    text = raw
            else:
                text = _extract_page_clean(page)
                extra = _ocr_text_images(page)
                if extra:
                    text = extra + "\n" + text
            pages.append({"source": path.name, "page_number": i + 1,
                          "text": text, "section_type": "content"})
    return pages