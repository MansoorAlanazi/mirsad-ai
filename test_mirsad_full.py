"""الاختبار الشامل لـ Mirsad AI: فحص الفهرسة ثم الأسئلة عبر الخادم الشغال.
الاستخدام: python test_mirsad_full.py"""
import json
import os
import re
import statistics
import sys
import time
from collections import Counter

import requests

from ingestion.chunking import chunk_pages
from ingestion.doc_card import build_doc_card
from ingestion.pdf_loader import load_pdf
from ingestion.text_cleaner import clean_text

URL = "http://127.0.0.1:8000/api/chat/stream"
SOURCE = "sample.pdf"
PDF_PATH = f"data/uploads/{SOURCE}"
FILES_URL = URL.replace("/chat/stream", "/files")
REFUSAL = ["لا تقدم", "لا يقدم", "لا تتضمن", "not mention", "no mention", "not provide", "not contain", "not include", "not state",
           "not specif", "not available", "no information", "لا يذكر", "لم يذكر", "لا تذكر", "لم تذكر",
           "غير مذكور", "لا يوجد", "غير متوفر", "لا يتضمن", "لم يرد", "لا يحتوي", "لا توجد"]

# (الفئة، السؤال، المطلوب في الإجابة، الدليل المطلوب في السياق)
# كل عنصر في القائمة إلزامي، و | تعني أي بديل منها. None = سؤال غير موجود في الملف.
Q = [
    ("meta", "Who are the authors of this paper?", ["Tufano", "Duarte", "Mazzarello", "Eshtiyagh", "Ratti", "Camps"], ["Tufano1", "Camps"]),
    ("meta", "What is the DOI of this paper?", ["10.1038/s41598-025-08098-9"], ["10.1038/s41598-025-08098-9"]),
    ("meta", "When was the paper received, accepted and published online?", ["29 January 2025", "19 June 2025", "08 July 2025|8 July 2025|July 8, 2025"], ["08 July 2025"]),
    ("meta", "What is the corresponding author's email?", ["fduarte@mit.edu"], ["fduarte@mit.edu"]),
    ("meta", "ما هو معرّف DOI لمجموعة البيانات؟", ["10.6084/m9.figshare.28302494"], ["figshare.28302494"]),
    ("table", "What percentage of foods were found in the database for London, Dubai and Boston?", ["56.1", "41.7", "71.1"], ["56.1%", "41.7%", "71.1%"]),
    ("table", "In London, what are the dietary fibers coefficient and p-value for obesity?", ["-2.5392", "0.001"], ["-2.5392"]),
    ("table", "In Boston, what are the potassium coefficient and p-value for obesity?", ["2.7189", "0.002"], ["2.7189"]),
    ("table", "In London, what is the potassium coefficient for obesity?", ["-1.9207"], ["-1.9207"]),
    ("table", "What is the coefficient of dietary fibers when predicting housing prices in London?", ["124.2368"], ["124.2368"]),
    ("table", "In Boston, what is the Meal Balance Index coefficient for home values?", ["-75,170"], ["-75,170"]),
    ("table", "What is the p-value of dietary fibers for rental prices in Dubai?", ["0.21"], ["-3.4064"]),
    ("table", "What is the weekly income coefficient for obesity in London?", ["-1.2446"], ["-1.2446"]),
    ("text", "What is the adjusted R-squared of the Boston socioeconomic obesity model?", ["0.145"], ["0.145"]),
    ("text", "What are the R-squared values for the housing price models in London, Boston and the rental model in Dubai?", ["0.703", "0.725", "0.046"], ["0.703", "0.725", "0.046"]),
    ("text", "Which area in Dubai showed the lowest average dietary fiber?", ["Al Ttay"], ["Al Ttay"]),
    ("text", "Which sentence transformer model was used to match dishes?", ["bge-base-en-v1.5"], ["bge-base-en-v1.5"]),
    ("text", "Which GPU was used?", ["A5500"], ["A5500"]),
    ("text", "When were the online menus collected?", ["summer", "2023"], ["summer of 2023"]),
    ("back", "Which food delivery platforms were the data sourced from?", ["Grubhub", "JustEat|Just Eat|Just-Eat", "UberEats|Uber Eats", "Talabat", "Deliveroo"], ["Talabat", "Deliveroo"]),
    ("back", "What is the grant number?", ["PROJ-01041"], ["PROJ-01041"]),
    ("back", "Do the authors declare any competing interests?", ["no competing|not declare any|declare no"], ["no competing interests"]),
    ("arabic", "من هم مؤلفو الورقة؟", ["Tufano|فانو|توفاني", "Duarte|دوارت", "Camps|كامبس"], ["Tufano1", "Camps"]),
    ("arabic", "كم معامل الألياف الغذائية وقيمة p للسمنة في بوسطن؟", ["-3.046", "0.004"], ["-3.046"]),
    ("arabic", "ما هي منصات التوصيل التي أُخذت منها البيانات؟", ["Talabat|طلبات", "Deliveroo|ديليفرو"], ["Talabat", "Deliveroo"]),
    ("arabic", "ما المنطقة في دبي التي سجلت أقل متوسط للألياف؟", ["Al Ttay|الطي|التاي"], ["Al Ttay"]),
    ("none", "What was the total budget of the study in US dollars?", None, None),
    ("none", "What is the obesity rate in Riyadh according to the paper?", None, None),
    ("none", "How many participants were interviewed?", None, None),
    ("none", "كم بلغت تكلفة جمع البيانات؟", None, None),
    ("table", "In Boston, what is the nutrient-rich score coefficient for home values?", ["144,100"], ["144,100"]),
    ("table", "What are the p-values of income and home values for obesity in Boston?", ["0.233", "0.223"], ["0.233", "0.223"]),
    ("back", "Is the code publicly available?", ["request"], ["upon reasonable request"]),
    ("arabic", "متى نُشرت الورقة إلكترونياً؟", ["2025", "08 July|8 July|8 يوليو|08 يوليو"], ["08 July 2025"]),
]

# الصفحات المتوقعة بنفس ترتيب الأسئلة (للتشخيص فقط)
PAGES = [[2], [2], [10, 11], [2], [10], [4], [6], [6], [6], [6], [7], [7], [7], [7], [6, 8], [9], [10], [10],
         [2, 9], [12], [12], [12], [2], [6, 8], [12], [9], [], [], [], [], [7], [7], [10], [11]]

# القيمة المميزة لكل جدول (فحص أن الأرقام مع عنوانها الصحيح)
TABLES = {1: "18,002", 2: "-2.5392", 3: "-3.046", 4: "124.2368", 5: "-75,170", 6: "-3.4064",
          7: "-1.2446", 8: "-1.4267"}


def norm(s):
    s = re.sub(r"\u2212\s*", "-", s.lower()).replace("\u00a0", " ")
    s = s.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩٫", "0123456789."))
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)
    return re.sub(r"\s+", " ", s)


def has(text, item):
    for alt in item.split("|"):
        a = norm(alt)
        if re.fullmatch(r"-?[\d.]+", a):  # رقم: لا نقبله كجزء من رقم أطول
            if re.search(rf"(?<![\d.]){re.escape(a)}(?!\.?\d)", text):
                return True
        elif a in text:
            return True
    return False


def ask(question):
    t0, first, sources, answer = time.perf_counter(), None, [], ""
    with requests.post(URL, json={"question": question}, stream=True, timeout=180) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            event = json.loads(line)
            if event["type"] == "sources":
                sources = event["sources"]
            elif event["type"] == "token":
                first = first or time.perf_counter() - t0
                answer += event["content"]
    return answer, sources, first or 0.0, time.perf_counter() - t0


def check(name, ok, detail=""):
    print(f"  {'✅' if ok else '❌'} {name}" + (f"  ({detail})" if detail and not ok else ""))
    return ok


def test_ingestion():
    print("=" * 80 + "\n1) فحص القراءة والتقطيع\n" + "=" * 80)
    pages = load_pdf(PDF_PATH)
    card = build_doc_card(SOURCE, pages)
    for p in pages:
        p["text"] = clean_text(p["text"])
        print(f"  - صفحة {p['page_number']:>2}: {len(p['text']):>5} حرف")
    chunks = chunk_pages(pages, chunk_size=1400, chunk_overlap=250)
    texts = [c["text"] for c in chunks]
    joined = norm(" ".join(texts))
    print(f"\nعدد المقاطع: {len(chunks)}\n")

    results = [
        check("الـ DOI بقي بعد التنظيف", "10.1038/s41598-025-08098-9" in joined),
        check("تاريخ النشر المحفوظ كصورة انقرأ (OCR)", "08 july 2025" in joined),
        check("لا توجد مقاطع صغيرة (أقل من 200 حرف)", all(len(t) >= 200 for t in texts),
              f"{sum(len(t) < 200 for t in texts)} مقاطع"),
        check("أكبر مقطع لا يتجاوز 2300 حرف", max(map(len, texts)) <= 2300, max(map(len, texts))),
        check("كلمة fibers سليمة", not any("fbi ers" in t for t in texts)),
        check("علامة السالب موحدة", not any("\u2212" in t for t in texts)),
        check("البطاقة فيها DOI والتواريخ الثلاثة",
              all(k in card for k in ("DOI:", "Received:", "Accepted:", "Published")), card),
    ]
    for number, value in TABLES.items():
        table = [t for t in texts if re.match(rf"Table {number}\s*[.:]", t) and "|" in t]
        results.append(check(f"Table {number} مع عنوانه وقيمته {value}",
                             any(has(norm(t), value) for t in table)))

    everything = [norm(t) for t in texts] + [norm(card)]
    absent = [e for q in Q if q[3] for e in q[3] if not any(has(t, e) for t in everything)]
    results.append(check("أدلة كل الأسئلة موجودة في المقاطع", not absent, absent))

    try:
        files = requests.get(FILES_URL, timeout=30).json()["files"]
        indexed = next((f["chunks"] for f in files if f["name"] == SOURCE), 0)
        results.append(check("فهرس الخادم مطابق للكود الحالي", indexed == len(chunks),
                             f"الخادم {indexed} والمحلي {len(chunks)}: أعد الفهرسة"))
    except requests.RequestException as e:
        results.append(check("الخادم شغال", False, e))
    print(f"\nفحوصات الفهرسة: {sum(results)}/{len(results)}")


def test_end_to_end():
    print("\n" + "=" * 80 + "\n2) الأسئلة عبر الخادم\n" + "=" * 80)
    cards = {}
    if os.path.exists("data/doc_cards.json"):
        with open("data/doc_cards.json", encoding="utf-8") as f:
            cards = json.load(f)
    try:
        ask("warm up")  # حتى لا يُحسب تحميل النموذج على أول سؤال
    except requests.RequestException as e:
        print(f"❌ تعذر الاتصال بالخادم: {e}")
        return

    results = []
    for i, ((cat, question, expected, evidence), pages_wanted) in enumerate(zip(Q, PAGES), 1):
        try:
            answer, sources, first, total = ask(question)
        except (requests.RequestException, ValueError) as e:
            answer, sources, first, total = f"خطأ: {e}", [], 0.0, 0.0
        context = norm(" ".join([s.get("text", "") for s in sources]
                                + [cards.get(k, "") for k in {s["source"] for s in sources}]))
        a = norm(answer)
        page_ok = not pages_wanted or any(
            s["page"] <= p <= s.get("page_end", s["page"]) for s in sources for p in pages_wanted)

        if "خطأ" in answer[:60] or not answer.strip():
            status, missing = "ERROR", []
        elif expected is None:
            missing, status = [], "PASS" if any(p in a for p in REFUSAL) else "HALLUCINATION"
        else:
            missing = [e for e in expected if not has(a, e)]
            found = all(has(context, e) for e in evidence)
            status = "PASS" if not missing else ("GENERATION" if found else "RETRIEVAL")

        notes = []
        if re.search(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]", answer):
            notes.append("محارف صينية")
        arabic_q = bool(re.search(r"[\u0600-\u06FF]", question))
        arabic_letters = len(re.findall(r"[\u0621-\u064A]", answer))
        if arabic_q and arabic_letters < 5 and expected is None:
            notes.append("الإجابة ليست بالعربية")
        if not arabic_q and arabic_letters > 20:
            notes.append("الإجابة ليست بالإنجليزية")
        if first > 2.0:
            notes.append("أول كلمة أبطأ من 2ث")
        if total > 5.0:
            notes.append("الإجمالي أبطأ من 5ث")

        results.append({"id": i, "cat": cat, "question": question, "status": status, "missing": missing,
                        "page_ok": page_ok, "notes": notes, "answer": answer,
                        "sources": [{"page": s["page"], "score": s.get("score")} for s in sources],
                        "first": round(first, 2), "total": round(total, 2)})
        print(f"\n[{i:02}] {status:<13} {first:5.2f}s {total:5.2f}s page_ok={page_ok}  {question}")
        print(f"     الإجابة: {' '.join(answer.split())[:400]}")
        if notes:
            print(f"     ملاحظات: {', '.join(notes)}")
        if status != "PASS":
            print(f"     ⚠️ مفقود: {missing}")
            for s in sources:
                print(f"       ص{s['page']} score={s.get('score')} | {' '.join(s.get('text', '').split())[:90]}")

    print("\n" + "=" * 80)
    for cat in dict.fromkeys(r["cat"] for r in results):
        group = [r for r in results if r["cat"] == cat]
        print(f"{cat:<7} {sum(r['status'] == 'PASS' for r in group)}/{len(group)}")
    passed = sum(r["status"] == "PASS" for r in results)
    print(f"النتيجة: {passed}/{len(results)} ({100 * passed / len(results):.0f}%)")
    print("تصنيف:", dict(Counter(r["status"] for r in results)))
    print(f"وسيط أول كلمة {statistics.median(r['first'] for r in results):.2f}ث | "
          f"وسيط الإجمالي {statistics.median(r['total'] for r in results):.2f}ث | "
          f"أبطأ إجمالي {max(r['total'] for r in results):.2f}ث")
    with open("test_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("التفاصيل محفوظة في test_results.json")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    test_ingestion()
    test_end_to_end()