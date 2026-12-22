import pymupdf
from pathlib import Path
from typing import List, Dict


def load_pdf(file_path: str) -> List[Dict]:
    """
    تستخرج النصوص من ملف PDF صفحة بصفحة مع الاحتفاظ باسم الملف ورقم الصفحة.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"الملف غير موجود: {file_path}")

    doc = pymupdf.open(path)
    pages_data = []

    for page_index in range(len(doc)):
        page = doc[page_index]
        text = page.get_text("text").strip()

        # نتجاهل الصفحات الفارغة تماماً
        if text:
            pages_data.append({
                "text": text,
                "page_number": page_index + 1,
                "source": path.name
            })

    doc.close()
    return pages_data


if __name__ == "__main__":
    # اختبار سريع للملف: ضع أي ملف PDF داخل مجلد data/uploads وعدّل الاسم هنا
    sample_file = "data/uploads/sample.pdf"
    try:
        pages = load_pdf(sample_file)
        print(f"تم استخراج {len(pages)} صفحة من الملف: {sample_file}\n")
        if pages:
            print("--- معاينة أول صفحة ---")
            print(f"المصدر: {pages[0]['source']} | صفحة: {pages[0]['page_number']}")
            print(pages[0]['text'][:500])
    except FileNotFoundError as e:
        print(e)