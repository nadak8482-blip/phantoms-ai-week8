import json
import os
from dataclasses import dataclass
from typing import Any


@dataclass
class PipelineConfig:
    name: str
    chunk_size: int
    top_k: int


def run_rag_pipeline(question: str, config: PipelineConfig) -> dict[str, Any]:
    """
    استبدل محتوى هذه الدالة باستدعاء الـ RAG الحقيقي في مشروعك.
    المتوقع إرجاعه:
    {
        "answer": "...",
        "retrieved_chunks": [
            {"source_file": "document_1.pdf", "page": 1, "text": "..."}
        ]
    }
    """
    # مثال افتراضي للتجربة السريعة إذا لم تربط الـ pipeline بعد
    _ = (question, config)
    return {
        "answer": "لا تتوفر هذه المعلومة في المستند.",
        "retrieved_chunks": [],
    }


def is_idk_response(answer: str) -> bool:
    normalized = answer.strip().lower()
    idk_markers = [
        "لا أعلم",
        "لا اعلم",
        "غير مذكور",
        "غير متوفر",
        "لا توجد معلومات",
        "لا يحتوي المستند",
        "i don't know",
        "not mentioned",
        "هنراجع سؤالك",
    ]
    return any(marker in normalized for marker in idk_markers)


def check_retrieval_hit(item: dict[str, Any], chunks: list[dict[str, Any]], top_k: int) -> bool:
    if item["type"] == "unanswerable":
        return True

    expected_file = item.get("source_file")
    expected_page = item.get("page")

    for chunk in chunks[:top_k]:
        file_match = (expected_file is None) or (chunk.get("source_file") == expected_file)
        page_match = (expected_page is None) or (chunk.get("page") == expected_page)
        if file_match and page_match:
            return True
    return False


def heuristic_answer_score(item: dict[str, Any], answer: str) -> str:
    """تقييم مبدئي سريع (صح / جزئي / غلط) قبل المقارنة مع LLM Judge أو التقييم اليدوي."""
    if item["type"] == "unanswerable":
        return "correct" if is_idk_response(answer) else "incorrect"

    if is_idk_response(answer):
        return "incorrect"

    keywords = item.get("expected_keywords", [])
    if not keywords:
        return "partial"

    matched = sum(1 for kw in keywords if kw.lower() in answer.lower())
    ratio = matched / len(keywords)
    if ratio >= 0.66:
        return "correct"
    if ratio > 0:
        return "partial"
    return "incorrect"


def llm_judge_answer(item: dict[str, Any], answer: str, chunks: list[dict[str, Any]]) -> str | None:
    """تقييم اختياري عبر LLM إذا كان OPENAI_API_KEY متوفراً."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None

    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        context_text = "\n".join(c.get("text", "") for c in chunks[:5])
        prompt = (
            "أنت مقيم لأنظمة RAG. قيّم إجابة النموذج مقارنة بالإجابة المرجعية والسياق.\n"
            "أعد كلمة واحدة فقط من هذه الثلاث: correct أو partial أو incorrect.\n\n"
            f"السؤال: {item['question']}\n"
            f"الإجابة المرجعية: {item['expected_answer']}\n"
            f"السياق المسترجع: {context_text}\n"
            f"إجابة النظام: {answer}\n"
        )
        resp = client.chat.completions.create(
            model=os.getenv("JUDGE_MODEL", "gpt-4o-mini"),
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        verdict = (resp.choices[0].message.content or "").strip().lower()
        for valid in ("correct", "partial", "incorrect"):
            if valid in verdict:
                return valid
    except Exception:
        return None
    return None


def evaluate_config(dataset: list[dict[str, Any]], config: PipelineConfig) -> dict[str, Any]:
    results = []
    hits = 0
    correct_answers = 0
    idk_total = 0
    idk_correct = 0

    for item in dataset:
        out = run_rag_pipeline(item["question"], config)
        answer = out.get("answer", "")
        chunks = out.get("retrieved_chunks", [])

        hit = check_retrieval_hit(item, chunks, config.top_k)
        if hit:
            hits += 1

        auto_grade = heuristic_answer_score(item, answer)
        judge_grade = llm_judge_answer(item, answer, chunks)
        final_grade = judge_grade or auto_grade

        if final_grade == "correct":
            correct_answers += 1

        if item["type"] == "unanswerable":
            idk_total += 1
            if is_idk_response(answer):
                idk_correct += 1

        results.append(
            {
                "id": item["id"],
                "type": item["type"],
                "question": item["question"],
                "hit": hit,
                "auto_grade": auto_grade,
                "llm_judge_grade": judge_grade,
                "final_grade": final_grade,
                "answer": answer,
                "top_chunks": chunks[: config.top_k],
            }
        )

    total = len(dataset)
    metrics = {
        "config_name": config.name,
        "chunk_size": config.chunk_size,
        "top_k": config.top_k,
        "hit_rate": round((hits / total) * 100, 1) if total else 0.0,
        "answer_accuracy_pct": round((correct_answers / total) * 100, 1) if total else 0.0,
        "idk_accuracy_pct": round((idk_correct / idk_total) * 100, 1) if idk_total else 0.0,
        "details": results,
    }
    return metrics


def main() -> None:
    with open("golden_dataset.json", "r", encoding="utf-8") as f:
        dataset = json.load(f)

    configs = [
        PipelineConfig(name="Config_A (chunk=512, k=3)", chunk_size=512, top_k=3),
        PipelineConfig(name="Config_B (chunk=1024, k=5)", chunk_size=1024, top_k=5),
    ]

    all_reports = []
    print("| النسخة | Chunk Size | Top-k | Hit Rate | دقة الإجابة | معدل I don't know الصح |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")

    for cfg in configs:
        report = evaluate_config(dataset, cfg)
        all_reports.append(report)
        print(
            f"| {report['config_name']} | {report['chunk_size']} | {report['top_k']} | "
            f"{report['hit_rate']}% | {report['answer_accuracy_pct']}% | {report['idk_accuracy_pct']}% |"
        )

    with open("evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(all_reports, f, ensure_ascii=False, indent=2)

    print("\nتم حفظ النتائج التفصيلية في evaluation_results.json")


if __name__ == "__main__":
    main()
