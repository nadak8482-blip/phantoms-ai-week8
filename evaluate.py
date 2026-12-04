import glob
import json
import os
from dotenv import load_dotenv
import chromadb
from pypdf import PdfReader

load_dotenv()

GOLDEN_PATH = "golden_dataset.json"
OUTPUT_PATH = "eval_results.json"

VARIANTS = [
    {
        "name": "v1_chunk500_k3",
        "chunk_size": 500,
        "overlap": 80,
        "top_k": 3,
    },
    {
        "name": "v2_chunk700_k5",
        "chunk_size": 700,
        "overlap": 120,
        "top_k": 5,
    },
]

RAG_SYSTEM_PROMPT = """أنت مساعد دقيق يعتمد حصرياً على السياق المرفق (Context).
- أجب من المعلومات المذكورة في Context فقط ولا تستخدم معلومات خارجية.
- إذا لم تجد الإجابة في Context، اكتب بالحرف: "مش موجود في المستند".
- اذكر المصدر في نهاية الإجابة بصيغة: (المصدر: <اسم الملف>، صفحة <رقم الصفحة>).
"""

JUDGE_SYSTEM_PROMPT = """أنت مقيّم صارم لأنظمة RAG. قارن إجابة النظام بالإجابة المرجعية والسياق المسترجع.
أعد JSON صالحاً فقط بالشكل التالي بدون أي نص إضافي:
{
  "verdict": "correct" | "partial" | "incorrect",
  "faithful_to_context": true | false,
  "reason": "سبب مختصر جداً"
}
"""


def find_pdf() -> str:
    for folder in [".", "..", "../.."]:
        pdfs = sorted(glob.glob(os.path.join(folder, "*.pdf")))
        if pdfs:
            return pdfs[0]
    raise FileNotFoundError("لم يتم العثور على ملف PDF.")


def extract_pages(pdf_path: str) -> list[tuple[int, str]]:
    reader = PdfReader(pdf_path)
    pages = []
    for p_num, page in enumerate(reader.pages, start=1):
        txt = " ".join((page.extract_text() or "").split())
        if txt:
            pages.append((p_num, txt))
    if not pages:
        raise ValueError("ملف PDF لا يحتوي على نص قابل للاستخراج.")
    return pages


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    chunks = []
    start = 0
    step = max(chunk_size - overlap, 1)
    while start < len(text):
        end = min(start + chunk_size, len(text))
        part = text[start:end].strip()
        if part:
            chunks.append(part)
        if end >= text:
            break
        start += step
    return chunks


def build_collection(pages: list[tuple[int, str]], source_name: str, variant_name: str, chunk_size: int, overlap: int):
    ids, docs, metas = [], [], []
    idx = 0
    for page_num, text in pages:
        for piece in chunk_text(text, chunk_size, overlap):
            ids.append(f"{variant_name}_{idx}")
            docs.append(piece)
            metas.append({"source": source_name, "page": page_num, "chunk_index": idx})
            idx += 1

    client = chromadb.Client()
    col_name = f"eval_{variant_name}"
    try:
        client.delete_collection(name=col_name)
    except Exception:
        pass
    col = client.create_collection(name=col_name)
    col.add(ids=ids, documents=docs, metadatas=metas)
    return col


def call_gemini(system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return "[GEMINI_API_KEY غير مضبوط]"
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
            ),
        )
        return (resp.text or "").strip()
    except Exception as exc:
        return f"[خطأ في استدعاء LLM]: {exc}"


def llm_judge(question: str, expected_answer: str, model_answer: str, context_str: str) -> dict:
    prompt = (
        f"السؤال: {question}\n"
        f"الإجابة المرجعية: {expected_answer}\n"
        f"إجابة النظام: {model_answer}\n"
        f"السياق المسترجع:\n{context_str}"
    )
    raw = call_gemini(JUDGE_SYSTEM_PROMPT, prompt, temperature=0.0)
    cleaned = raw.replace("```json", "").replace("```", "").strip()
    try:
        parsed = json.loads(cleaned)
        return {
            "verdict": parsed.get("verdict", "unknown"),
            "faithful_to_context": bool(parsed.get("faithful_to_context", False)),
            "reason": parsed.get("reason", ""),
        }
    except Exception:
        return {
            "verdict": "parse_error",
            "faithful_to_context": False,
            "reason": raw[:200],
        }


def is_idk_response(answer: str) -> bool:
    idk_markers = ["مش موجود في المستند", "غير موجود في المستند", "لا أعلم", "مش متوفر"]
    lowered = answer.strip()
    return any(m in lowered for m in idk_markers)


def evaluate_variant(pages: list[tuple[int, str]], source_name: str, golden: list[dict], variant: dict) -> dict:
    col = build_collection(
        pages=pages,
        source_name=source_name,
        variant_name=variant["name"],
        chunk_size=variant["chunk_size"],
        overlap=variant["overlap"],
    )

    answerable_items = [q for q in golden if q.get("answerable", True)]
    unanswerable_items = [q for q in golden if not q.get("answerable", True)]

    hits = 0
    idk_correct = 0
    llm_correct = 0
    llm_partial = 0
    llm_faithful = 0
    detailed_rows = []

    for item in golden:
        q = item["question"]
        res = col.query(query_texts=[q], n_results=variant["top_k"])
        r_docs = res["documents"][0] if res.get("documents") and res["documents"][0] else []
        r_metas = res["metadatas"][0] if res.get("metadatas") and res["metadatas"][0] else []

        retrieved_pages = [m.get("page") for m in r_metas]
        retrieved_sources = [m.get("source") for m in r_metas]

        hit = None
        if item.get("answerable", True):
            exp_page = item.get("expected_page")
            exp_src = item.get("expected_source")
            hit = any(
                (p == exp_page) and (exp_src is None or s == exp_src)
                for p, s in zip(retrieved_pages, retrieved_sources)
            )
            if hit:
                hits += 1

        context_str = "\n\n".join(
            f"[مقطع {i} | ملف: {m.get('source')} | صفحة: {m.get('page')}]\n{d}"
            for i, (d, m) in enumerate(zip(r_docs, r_metas), start=1)
        )
        user_prompt = f"Context:\n{context_str}\n\nالسؤال:\n{q}"
        answer = call_gemini(RAG_SYSTEM_PROMPT, user_prompt, temperature=0.1)

        if not item.get("answerable", True) and is_idk_response(answer):
            idk_correct += 1

        judge = llm_judge(q, item.get("expected_answer", ""), answer, context_str)
        if judge["verdict"] == "correct":
            llm_correct += 1
        elif judge["verdict"] == "partial":
            llm_partial += 1
        if judge["faithful_to_context"]:
            llm_faithful += 1

        detailed_rows.append(
            {
                "id": item["id"],
                "type": item["type"],
                "question": q,
                "answerable": item.get("answerable", True),
                "expected_answer": item.get("expected_answer"),
                "expected_page": item.get("expected_page"),
                "retrieved_pages": retrieved_pages,
                "hit_in_top_k": hit,
                "model_answer": answer,
                "llm_judge": judge,
                "human_grade": "",  # املأه يدوياً: صح / جزئي / غلط
            }
        )

    hit_rate = round(hits / len(answerable_items), 3) if answerable_items else 0.0
    idk_rate = round(idk_correct / len(unanswerable_items), 3) if unanswerable_items else 0.0
    faithfulness_rate = round(llm_faithful / len(golden), 3) if golden else 0.0

    return {
        "variant": variant,
        "metrics": {
            "hit_rate": hit_rate,
            "hits_count": f"{hits}/{len(answerable_items)}",
            "idk_accuracy": idk_rate,
            "idk_count": f"{idk_correct}/{len(unanswerable_items)}",
            "llm_judge_correct": llm_correct,
            "llm_judge_partial": llm_partial,
            "llm_faithfulness_rate": faithfulness_rate,
        },
        "rows": detailed_rows,
    }


def main():
    with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
        golden = json.load(f)

    pdf_path = find_pdf()
    source_name = os.path.basename(pdf_path)
    pages = extract_pages(pdf_path)

    all_variant_reports = []
    print(f"المستند: {source_name} | عدد الأسئلة في Golden Dataset: {len(golden)}\n")

    for var in VARIANTS:
        rep = evaluate_variant(pages, source_name, golden, var)
        all_variant_reports.append(rep)
        m = rep["metrics"]
        print(
            f"[{var['name']}] Hit Rate: {m['hit_rate']} ({m['hits_count']}) | "
            f"IDK Rate: {m['idk_accuracy']} ({m['idk_count']}) | "
            f"LLM Correct: {m['llm_judge_correct']}/{len(golden)} | "
            f"Faithfulness: {m['llm_faithfulness_rate']}"
        )

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(all_variant_reports, f, ensure_ascii=False, indent=2)

    print(f"\nتم حفظ التفاصيل الكاملة في {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
