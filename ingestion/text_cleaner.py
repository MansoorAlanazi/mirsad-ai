import re


def clean_text(text: str) -> str:
    """
    تنظف النص المستخرج من ملفات PDF لتحسين جودة التقسيم والبحث الدلالي.
    """
    if not text:
        return ""

    # 1. دمج الكلمات الإنجليزية المقسومة بشرطة في نهاية السطر
    # مثال: "infor-\nmation" -> "information"
    text = re.sub(r"-\s*\n\s*", "", text)

    # 2. توحيد الأسطر الجديدة والمسافات المتكررة
    # تحويل أي عدد من المسافات أو الـ Tabs داخل السطر إلى مسافة واحدة
    text = re.sub(r"[ \t]+", " ", text)

    # تقليل الأسطر الفارغة المتكررة (3 أسطر أو أكثر) إلى سطرين كحد أقصى
    text = re.sub(r"\n{3,}", "\n\n", text)

    # إزالة أسطر تذييل الصفحات وروابط DOI المتكررة
    text = re.sub(r"https?://doi\.org/\S+", "", text)
    text = re.sub(r"www\.nature\.com/scientificreports/?", "", text)

    # 3. إزالة المسافات الزائدة في بداية ونهاية كل سطر
    lines = [line.strip() for line in text.splitlines()]
    text = "\n".join(lines)

    return text.strip()


if __name__ == "__main__":
    # اختبار سريع مع نص فيه مشاكل شائعة في ملفات PDF
    sample_dirty_text = """
    This is   a   sample   para-
    graph with    extra   spaces.



    وهنا نص   عربي    مع مسافات   زايدة.
    """
    cleaned = clean_text(sample_dirty_text)
    print("--- النص قبل التنظيف ---")
    print(repr(sample_dirty_text))
    print("\n--- النص بعد التنظيف ---")
    print(cleaned)