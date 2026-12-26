"""اختبار الملف العربي sample2.pdf. الخادم شغال وفيه sample2.pdf فقط.
الاستخدام: python test_mirsad_ar.py"""
import json
import re
import statistics
import sys
from collections import Counter

from test_mirsad_full import REFUSAL, ask

# (السؤال، المطلوب في الإجابة، الدليل في السياق). "|" تعني بدائل. None = غير موجود في الملف.
Q = [
    ("كم سعرة حرارية تحتاج الأنثى في اليوم؟", ["2000"], ["2000 سعرة"]),
    ("كم سعرة حرارية يحتاج الرجل في اليوم؟", ["2500"], ["2500"]),
    ("ما الكمية الموصى بها من الألياف يومياً للنساء والرجال؟", ["25", "38"], ["25 جرام", "38 جرام"]),
    ("كم يجب أن تستهلك النساء من الكالسيوم بعد انقطاع الطمث؟", ["1200"], ["1200"]),
    ("ما جرعة فيتامين د اليومية لمن تجاوز عمره 70 عاماً؟", ["800"], ["800"]),
    ("ما الحد الأعلى للصوديوم في اليوم؟", ["2300|2.3"], ["2300"]),
    ("ما نطاق مؤشر كتلة الجسم للوزن الطبيعي؟", ["18.5", "24.9"], ["18.5", "24.9"]),
    ("متى يعتبر فقدان الوزن شديداً؟", ["10"], ["فقدان وزن شديد"]),
    ("نقص أي عنصر يسبب تبييض الشعر المبكر؟", ["السيلينيوم|سيلينيوم"], ["تبييض"]),
    ("ضعف الرؤية الليلية يدل على نقص ماذا؟", ["فيتامين أ|فيتامين A"], ["الرؤية الليلية"]),
    ("تضخم الغدة الدرقية يدل على نقص أي عنصر؟", ["اليود"], ["تضخم الغدة"]),
    ("ما محيط الخصر الذي يزيد الخطر عند النساء والرجال؟", ["35", "40"], ["محيط الخصر"]),
    ("ما كمية العصير المسموحة للطفل من سنة إلى ثلاث سنوات؟", ["120|4 أونص"], ["120 مل"]),
    ("كم كوب حليب يحتاج من عمره بين 9 و18 عاماً؟", ["3|ثلاث"], ["3 أكواب"]),
    ("ما حجم الطبق المستخدم في طريقة الطبق لمرضى السكري؟", ["9"], ["9 بوصة"]),
    ("كم جرام كربوهيدرات يومياً لمن يتناول 1800 سعرة ويريد 45% منها كربوهيدرات؟", ["200|202.5"], ["202.5"]),
    ("كم الحد اليومي للكربوهيدرات في حمية الكيتو؟", ["50"], ["50 جر"]),
    ("في أي عام استخدمت حمية الكيتو أول مرة ولعلاج ماذا؟", ["1924", "الصرع"], ["1924"]),
    ("ما نسب الكربوهيدرات والدهون والبروتين في الكيتو القياسي؟", ["10", "70", "20"], ["التقليدي"]),
    ("من هم النباتيون بشكل تام (فيجان)؟", ["البيض", "الحليب|الألبان"], ["فيجان"]),
    ("ما الذي يزيد امتصاص الحديد النباتي؟", ["فيتامين سي|فيتامين C|فيتامين ج"], ["امتصاص الحديد"]),
    ("ما هي حمية الداش؟", ["ضغط الدم"], ["حمية الداش"]),
    ("Which vitamin helps prevent neural tube defects in pregnancy?", ["folic|folate|فوليك|الفولات"], ["حمض الفوليك"]),
    ("ما رأي الملف في الصيام المتقطع؟", None, None),
    ("كم سعر الاشتراك في حمية الكيتو بالريال؟", None, None),
    ("من هو مؤلف هذا الملف؟", None, None),
    ("كم ساعة نوم يحتاجها الرياضي حسب الملف؟", None, None),
]

_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫", "01234567890123456789.")


def norm(s):
    s = s.lower().translate(_DIGITS)
    s = re.sub(r"[\u064B-\u0652\u0640]", "", s)  # التشكيل والتطويل
    s = re.sub("[أإآ]", "ا", s).replace("ى", "ي").replace("ة", "ه")
    s = re.sub(r"(?<=\d)[,٬](?=\d{3})", "", s)
    return re.sub(r"\s+", " ", s)


def has(text, item):
    for alt in item.split("|"):
        a = norm(alt)
        if re.fullmatch(r"[\d.]+", a):
            if re.search(rf"(?<![\d.]){re.escape(a)}(?!\.?\d)", text):
                return True
        elif a in text:
            return True
    return False


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    refusals = [norm(p) for p in REFUSAL + ["لم تذكر", "لا يشير", "لم يشر", "لا توجد معلومات"]]
    ask("مرحبا")
    results = []
    for i, (question, expected, evidence) in enumerate(Q, 1):
        answer, sources, first, total = ask(question)
        a, context = norm(answer), norm(" ".join(s.get("text", "") for s in sources))
        if expected is None:
            missing, status = [], "PASS" if any(p in a for p in refusals) else "HALLUCINATION"
        else:
            missing = [e for e in expected if not has(a, e)]
            found = all(has(context, e) for e in evidence)
            status = "PASS" if not missing else ("GENERATION" if found else "RETRIEVAL")
        results.append({"id": i, "question": question, "status": status, "missing": missing,
                        "answer": answer, "pages": [s["page"] for s in sources],
                        "first": round(first, 2), "total": round(total, 2)})
        print(f"[{i:02}] {status:<13} {first:5.2f}s {total:5.2f}s  {question}")
        print(f"     {' '.join(answer.split())[:250]}")
        if status != "PASS":
            print(f"     ⚠️ مفقود: {missing} | الصفحات: {results[-1]['pages']}")
    passed = sum(r["status"] == "PASS" for r in results)
    print(f"\nالنتيجة: {passed}/{len(results)} ({100 * passed / len(results):.0f}%)  {dict(Counter(r['status'] for r in results))}")
    print(f"وسيط أول كلمة {statistics.median(r['first'] for r in results):.2f}ث | "
          f"وسيط الإجمالي {statistics.median(r['total'] for r in results):.2f}ث")
    with open("test_results_ar.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()