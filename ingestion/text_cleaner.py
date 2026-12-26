import re
import unicodedata

# ligatures (ﬁ ﬂ) and Arabic presentation forms only; superscripts stay as they are
_PRESENTATION = re.compile(r"[\uFB00-\uFDFF\uFE70-\uFEFC]+")

_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def clean_text(text: str) -> str:
    """تنظيف نص PDF بدون حذف معلومات (مثل DOI)."""
    if not text:
        return ""
    text = text.replace("\u200b", "").replace("\ufeff", "").replace("\xad", "")
    text = _PRESENTATION.sub(lambda m: unicodedata.normalize("NFKC", m.group()), text)
    text = text.translate(_DIGITS)  # ٢٠٠٠ و ۱۲ -> أرقام موحدة للبحث
    text = text.replace("\u00a0", " ")
    text = text.replace("\uf0b7", "•")
    # مسافة مفقودة بين الكلمة العربية والرقم: "النساء38"
    text = re.sub(r"(?<=[\u0621-\u064A])(?=\d)|(?<=\d)(?=[\u0621-\u064A])", " ", text)
    text = re.sub(r"\u2212[ \t]*", "-", text)  # "− 3.046" -> "-3.046"
    # دمج الكلمات المقسومة فقط بين حرفين، حتى لا تتأثر الأرقام وخلايا "-"
    text = re.sub(r"(?<=[a-z])-[ \t]*\n[ \t]*(?=[a-z])", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"www\.nature\.com/scientificreports/?", "", text)
    text = "\n".join(line.strip() for line in text.splitlines())
    return re.sub(r"\n{3,}", "\n\n", text).strip()