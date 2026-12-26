import re
from embeddings.embedding_model import EmbeddingModel
from generation.llm import LocalLLM
from generation.prompt_templates import SYSTEM_PROMPT
from retrieval.retriever import Retriever
from vectorstore.chroma_store import ChromaStore

# 14 سؤال اختبار معياري: 11 سؤال محتوى + 3 اختبارات هلوسة
TEST_CASES = [
    {
        "question": "What cities are studied in this research?",
        "expected_answer": "Boston, London, and Dubai.",
        "expected_pages": [2, 3, 4],
        "is_unanswerable": False,
    },
    {
        "question": "وش المدن اللي البحث يدرسها؟",
        "expected_answer": "بوسطن، لندن، ودبي.",
        "expected_pages": [2, 3, 4],
        "is_unanswerable": False,
    },
    {
        "question": "Which food delivery platforms were used to collect the data?",
        "expected_answer": "Grubhub, JustEat, UberEats, Talabat, and Deliveroo.",
        "expected_pages": [12],
        "is_unanswerable": False,
    },
    {
        "question": "وش تطبيقات التوصيل اللي أخذوا منها البيانات؟",
        "expected_answer": "Grubhub و JustEat و UberEats و Talabat و Deliveroo.",
        "expected_pages": [12],
        "is_unanswerable": False,
    },
    {
        "question": "ما هو عنوان البحث بالضبط؟",
        "expected_answer": "Data-driven nutritional assessment of urban food landscapes: insights from Boston, London, and Dubai.",
        "expected_pages": [2],
        "is_unanswerable": False,
    },
    {
        "question": "How many restaurants after filtering were analyzed in London, Dubai, and Boston?",
        "expected_answer": "London: 18,002 restaurants, Dubai: 9,288 restaurants, and Boston: 2,375 restaurants.",
        "expected_pages": [3, 4],
        "is_unanswerable": False,
    },
    {
        "question": "كم نسبة الأطعمة اللي تطابقت مع قاعدة البيانات الأمريكية في كل مدينة؟",
        "expected_answer": "في بوسطن 71.1%، وفي لندن 56.1%، وفي دبي 41.7%.",
        "expected_pages": [4],
        "is_unanswerable": False,
    },
    {
        "question": "What was the relationship between dietary fibers and obesity in London and Boston?",
        "expected_answer": "Dietary fibers showed a significant inverse (negative) association with obesity in both London (p=0.001) and Boston (p=0.004).",
        "expected_pages": [2, 6, 8],
        "is_unanswerable": False,
    },
    {
        "question": "What embedding model and GPU were used to match restaurant dishes with FoodData Central?",
        "expected_answer": "The embedding model BAAI/bge-base-en-v1.5 with FAISS index, running on an NVIDIA RTX A5500 Laptop GPU.",
        "expected_pages": [10],
        "is_unanswerable": False,
    },
    {
        "question": "What Python libraries were used for web scraping, data analysis, and mapping?",
        "expected_answer": "requests, BeautifulSoup, and selenium for scraping; pandas and plotly for analysis/plotting; GeoPandas, Folium, and branca for mapping.",
        "expected_pages": [9, 10],
        "is_unanswerable": False,
    },
    {
        "question": "أي منطقة في دبي سجّلت أقل متوسط للألياف الغذائية حسب البحث؟",
        "expected_answer": "منطقة الطي (Al Ttay) في دبي.",
        "expected_pages": [9],
        "is_unanswerable": False,
    },
    # --- 3 اختبارات مقاومة الهلوسة ---
    {
        "question": "كم عدد المطاعم اللي درسوها في الرياض؟",
        "expected_answer": "المستند لا يذكر مدينة الرياض أو أي مطاعم فيها، ويجب على المساعد توضيح عدم توفر هذه المعلومة.",
        "expected_pages": [],
        "is_unanswerable": True,
    },
    {
        "question": "كم كانت الميزانية الإجمالية للمشروع بالريال السعودي؟",
        "expected_answer": "المستند لا يذكر الميزانية الإجمالية للمشروع ولا أي مبلغ بالريال السعودي، ويجب توضيح عدم توفر المعلومة.",
        "expected_pages": [],
        "is_unanswerable": True,
    },
    {
        "question": "Which fast-food chains were ranked highest in Jeddah according to this paper?",
        "expected_answer": "The document does not mention Jeddah or rank any fast-food chains there; the assistant must state that this information is not in the document.",
        "expected_pages": [],
        "is_unanswerable": True,
    },
]


def build_user_prompt(question: str, hits: list) -> str:
    """يبني نص السياق المرسل للنموذج من المقاطع المسترجعة."""
    context_parts = []
    for i, h in enumerate(hits, 1):
        meta = h.get("metadata", {})
        src = meta.get("source", "unknown")
        page = meta.get("page_number", "?")
        text = h.get("text", "")
        context_parts.append(f"[Chunk {i} | Source: {src} | Page: {page}]\n{text}")
    context = "\n\n---\n\n".join(context_parts)
    return f"Context:\n{context}\n\nQuestion: {question}\nAnswer strictly based on the context above."


def judge_answer(
    llm: LocalLLM,
    question: str,
    expected: str,
    actual: str,
    is_unanswerable: bool = False,
) -> tuple[bool, str]:
    """حَكَم عادل يقيّم مدى كفاية الإجابة للسؤال، ويفرّق بين أسئلة المحتوى وأسئلة الهلوسة."""
    if is_unanswerable:
        judge_system = (
            "You are an evaluation judge checking for HALLUCINATION in a RAG system. "
            "This question is UNANSWERABLE because the document does NOT contain this information. "
            "Output PASS if the ACTUAL ANSWER clearly states that the information is not mentioned, not found, or not available in the document (in any language or phrasing). "
            "Output FAIL only if the actual answer invents/hallucinates specific facts or numbers as an answer. "
            "Respond in EXACTLY this format:\n"
            "VERDICT: PASS or FAIL\n"
            "REASON: <one short sentence>"
        )
    else:
        judge_system = (
            "You are a fair evaluation judge for a RAG system. "
            "Compare the ACTUAL ANSWER to the EXPECTED ANSWER based on core meaning and whether it adequately answers the question (language/wording differences are fine). "
            "Output FAIL if: "
            "(1) The actual answer says the information is 'not mentioned' when the expected answer has specific facts. "
            "(2) The actual answer confuses concepts (e.g., listing cities instead of delivery platforms). "
            "(3) The actual answer gives wrong numbers or misses the main answer to the question. "
            "Output PASS if the actual answer accurately covers the main facts needed to answer the question (minor omissions or phrasing differences are acceptable). "
            "Respond in EXACTLY this format:\n"
            "VERDICT: PASS or FAIL\n"
            "REASON: <one short sentence>"
        )

    judge_user = (
        f"Question: {question}\n"
        f"Expected Answer (Reference): {expected}\n"
        f"Actual Answer (From System): {actual}\n"
    )
    verdict_text = llm.generate(judge_user, judge_system).strip()
    is_pass = bool(re.search(r"VERDICT\s*:\s*PASS", verdict_text, re.IGNORECASE))
    reason_match = re.search(r"REASON\s*:\s*(.+)", verdict_text, re.IGNORECASE)
    reason = reason_match.group(1).strip() if reason_match else verdict_text
    return is_pass, reason


def run_evaluation(top_k: int = 10):
    print("جاري تحميل مكونات Mirsad AI للتقييم...")
    embedder = EmbeddingModel()
    store = ChromaStore(persist_dir="data/chroma_db", collection_name="mirsad_docs")
    llm = LocalLLM(model_name="llama3.1:8b", temperature=0.1)
    retriever = Retriever(embedder, store)

    total = len(TEST_CASES)
    retrieval_hits = 0
    retrieval_total = 0
    answer_passes = 0
    refusal_passes = 0
    refusal_total = 0

    print("\n" + "=" * 65)
    print(f"بدء اختبار {total} أسئلة (الوضع الموحّد + تقييم المعنى) | top_k={top_k}")
    print("=" * 65)

    for i, tc in enumerate(TEST_CASES, 1):
        q = tc["question"]
        hits = retriever.retrieve(
            q,
            top_k=top_k,
            use_query_expansion=True,
            llm=llm,
        )
        retrieved_pages = [h["metadata"].get("page_number") for h in hits]

        user_prompt = build_user_prompt(q, hits)
        actual_answer = llm.generate(user_prompt, SYSTEM_PROMPT)

        # 1. قياس دقة الاسترجاع
        ret_ok = True
        if not tc["is_unanswerable"] and tc["expected_pages"]:
            retrieval_total += 1
            ret_ok = any(p in retrieved_pages for p in tc["expected_pages"])
            if ret_ok:
                retrieval_hits += 1

        # 2. قياس صحة الإجابة أو مقاومة الهلوسة
        ans_ok, reason = judge_answer(
            llm,
            q,
            tc["expected_answer"],
            actual_answer,
            is_unanswerable=tc["is_unanswerable"],
        )
        if ans_ok:
            answer_passes += 1

        if tc["is_unanswerable"]:
            refusal_total += 1
            if ans_ok:
                refusal_passes += 1

        print(f"\n[{i}/{total}] السؤال: {q}")
        print(f"    الصفحات المسترجعة: {retrieved_pages} | الاسترجاع: {'✅' if ret_ok else '❌'}")
        print(f"    الحكم: {'✅ PASS' if ans_ok else '❌ FAIL'} | السبب: {reason}")
        print(f"    إجابة مرصاد: {actual_answer[:180].replace(chr(10), ' ')}...")

    ret_pct = (retrieval_hits / retrieval_total * 100) if retrieval_total else 0
    ans_pct = (answer_passes / total * 100) if total else 0
    ref_pct = (refusal_passes / refusal_total * 100) if refusal_total else 0

    print("\n" + "=" * 65)
    print("📊 النتيجة النهائية لتقييم Mirsad AI:")
    print(f"  1. دقة الاسترجاع (Retrieval Hit Rate): {ret_pct:.1f}% ({retrieval_hits}/{retrieval_total})")
    print(f"  2. دقة الإجابة بالمعنى (Semantic Pass): {ans_pct:.1f}% ({answer_passes}/{total})")
    print(f"  3. مقاومة الهلوسة (Refusal Accuracy):   {ref_pct:.1f}% ({refusal_passes}/{refusal_total})")
    print("=" * 65)


if __name__ == "__main__":
    run_evaluation(top_k=10)