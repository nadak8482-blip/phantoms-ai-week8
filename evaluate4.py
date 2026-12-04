import json
from app import ask_endpoint, AskRequest


def evaluate_run(dataset: list[dict], name: str, chunk_size: int, top_k: int, min_score: float) -> dict:
    hits = 0
    retrievable_count = 0
    correct_answers = 0
    idk_total = 0
    idk_correct = 0
    per_question = []

    for item in dataset:
        resp = ask_endpoint(
            AskRequest(
                question=item["question"],
                chunk_size=chunk_size,
                top_k=top_k,
                min_score=min_score,
            )
        )
        returned_files = [s.file for s in resp.sources]
        is_idk = resp.status == "not_found"

        if item["type"] == "unanswerable":
            idk_total += 1
            if is_idk:
                idk_correct += 1
                correct_answers += 1
            hit = is_idk
        else:
            retrievable_count += 1
            hit = item["expected_file"] in returned_files
            if hit:
                hits += 1
            kw_hits = sum(1 for kw in item["keywords"] if kw.lower() in resp.answer.lower())
            if resp.status == "answered" and kw_hits >= max(1, len(item["keywords"]) // 2):
                correct_answers += 1

        per_question.append(
            {
                "id": item["id"],
                "type": item["type"],
                "status": resp.status,
                "hit": hit,
                "answer": resp.answer,
            }
        )

    worst_3 = [q for q in per_question if not q["hit"] or q["status"] == "not_found" and q["type"] != "unanswerable"][:3]

    return {
        "run_name": name,
        "chunk_size": chunk_size,
        "top_k": top_k,
        "min_score": min_score,
        "hit_rate_pct": round((hits / max(1, retrievable_count)) * 100, 1),
        "answer_accuracy_pct": round((correct_answers / len(dataset)) * 100, 1),
        "idk_accuracy_pct": round((idk_correct / max(1, idk_total)) * 100, 1),
        "worst_3": worst_3,
    }


def main() -> None:
    with open("golden_dataset.json", "r", encoding="utf-8") as f:
        dataset = json.load(f)

    baseline = evaluate_run(dataset, "Baseline", chunk_size=300, top_k=2, min_score=0.20)
    improved = evaluate_run(dataset, "Improved", chunk_size=550, top_k=4, min_score=0.10)

    print("| النسخة | Chunk Size | Top-k | Min Score | Hit Rate | دقة الإجابة | I don't know الصح |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in (baseline, improved):
        print(
            f"| {r['run_name']} | {r['chunk_size']} | {r['top_k']} | {r['min_score']} | "
            f"{r['hit_rate_pct']}% | {r['answer_accuracy_pct']}% | {r['idk_accuracy_pct']}% |"
        )

    with open("results.json", "w", encoding="utf-8") as f:
        json.dump({"baseline": baseline, "improved": improved}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
