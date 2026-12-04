import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Smart Support RAG API")

KB_DIR = Path("kb_docs")


class AskRequest(BaseModel):
    question: str
    chunk_size: int = 500
    top_k: int = 3
    min_score: float = 0.12


class SourceItem(BaseModel):
    file: str
    score: float
    snippet: str


class AskResponse(BaseModel):
    status: Literal["answered", "not_found"]
    answer: str
    sources: list[SourceItem]


def load_chunks(chunk_size: int = 500, overlap: int = 80) -> list[dict]:
    chunks = []
    if not KB_DIR.exists():
        return chunks

    step = max(1, chunk_size - overlap)
    for file_path in sorted(KB_DIR.glob("*.md")):
        text = file_path.read_text(encoding="utf-8").strip()
        for idx in range(0, len(text), step):
            piece = text[idx : idx + chunk_size].strip()
            if piece:
                chunks.append({"file": file_path.name, "text": piece})
    return chunks


def retrieve_top_k(question: str, chunk_size: int, top_k: int) -> list[tuple[float, dict]]:
    q_words = {w.strip("؟?.,!()[]{}\"'").lower() for w in question.split() if len(w.strip("؟?.,!()[]{}\"'")) > 1}
    if not q_words:
        return []

    scored: list[tuple[float, dict]] = []
    for chunk in load_chunks(chunk_size=chunk_size):
        c_words = {w.strip("؟?.,!()[]{}\"'").lower() for w in chunk["text"].split() if len(w.strip("؟?.,!()[]{}\"'")) > 1}
        if not c_words:
            continue
        overlap_count = len(q_words.intersection(c_words))
        score = overlap_count / max(1, len(q_words))
        if score > 0:
            scored.append((score, chunk))

    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top_k]


def generate_answer_with_llm(question: str, top_chunks: list[tuple[float, dict]]) -> str:
    context = "\n\n".join(
        f"[{c['file']}]: {c['text']}" for _, c in top_chunks
    )
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        # بديل محلي مباشر يعتمد فقط على السياق المسترجع بدون مفاتيح خارجية
        return top_chunks[0][1]["text"][:350]

    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    prompt = (
        "أنت مساعد دعم فني. أجب عن سؤال العميل اعتماداً على السياق المرفق فقط.\n"
        "إذا لم تجد إجابة واضحة ومباشرة في السياق، قل بالضبط: NOT_FOUND.\n"
        "لا تخمّن ولا تضف معلومات من خارج السياق.\n\n"
        f"السياق:\n{context}\n\n"
        f"السؤال: {question}"
    )
    resp = client.chat.completions.create(
        model=os.getenv("RAG_MODEL", "gpt-4o-mini"),
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return (resp.choices[0].message.content or "").strip()


@app.post("/ask", response_model=AskResponse)
def ask_endpoint(req: AskRequest) -> AskResponse:
    if not req.question or not req.question.strip():
        raise HTTPException(status_code=400, detail="السؤال مطلوب.")

    retrieved = retrieve_top_k(req.question, req.chunk_size, req.top_k)
    if not retrieved or retrieved[0][0] < req.min_score:
        return AskResponse(
            status="not_found",
            answer="لم أجد إجابة مؤكدة في قاعدة المعرفة، وسيتم تحويل سؤالك إلى فريق الدعم البشري.",
            sources=[],
        )

    answer_text = generate_answer_with_llm(req.question, retrieved)
    if "NOT_FOUND" in answer_text.upper():
        return AskResponse(
            status="not_found",
            answer="لم أجد إجابة مؤكدة في قاعدة المعرفة، وسيتم تحويل سؤالك إلى فريق الدعم البشري.",
            sources=[],
        )

    sources = [
        SourceItem(file=ch["file"], score=round(sc, 3), snippet=ch["text"][:160])
        for sc, ch in retrieved
    ]
    return AskResponse(status="answered", answer=answer_text, sources=sources)
