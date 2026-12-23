from pathlib import Path
from typing import Dict, List
import easyocr
import fitz  # PyMuPDF
import torch

_OCR_READER = None


def _get_ocr_reader():
    """تحميل نموذج EasyOCR مرة واحدة فقط (عربي + إنجليزي) مع دعم CUDA."""
    global _OCR_READER
    if _OCR_READER is None:
        use_gpu = torch.cuda.is_available()
        device_label = "GPU (CUDA)" if use_gpu else "CPU"
        print(f"جاري تحميل نموذج OCR (ar + en) على {device_label} ...")
        _OCR_READER = easyocr.Reader(["ar", "en"], gpu=use_gpu)
    return _OCR_READER


def _ocr_page(page: fitz.Page, dpi: int = 300) -> str:
    """يحوّل صفحة PDF الممسوحة ضوئياً إلى صورة عالية الدقة ويستخرج النص منها."""
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=matrix, alpha=False)
    img_bytes = pix.tobytes("png")

    reader = _get_ocr_reader()
    results = reader.readtext(img_bytes, detail=0, paragraph=True)
    return "\n".join(results).strip()


def load_pdf(pdf_path: str, ocr_threshold: int = 50) -> List[Dict]:
    """
    يقرأ ملف PDF ويعيد قائمة بالصفحات.
    إذا كانت الصفحة ممسوحة ضوئياً (أقل من ocr_threshold حرف)، يشغّل عليها OCR تلقائياً.
    """
    path = Path(pdf_path)
    doc = fitz.open(str(path))
    pages: List[Dict] = []

    for page_index in range(len(doc)):
        page = doc[page_index]
        text = page.get_text("text").strip()

        if len(text) < ocr_threshold:
            print(f"صفحة {page_index + 1} ممسوحة ضوئياً في {path.name} — جاري تشغيل OCR...")
            text = _ocr_page(page, dpi=300)

        pages.append({
            "source": path.name,
            "page_number": page_index + 1,
            "text": text,
            "section_type": "content",
        })

    doc.close()
    return pages