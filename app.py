import os
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import chromadb

load_dotenv()

CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "w8d1_rag_docs")
TOP_K = 4
MAX_DISTANCE_THRESHOLD = 1.65

SYSTEM_PROMPT = """أنت مساعد يجيب من السياق المرفق فقط.
- أجب بدقة ومن المعلومات المذكورة في Context فقط.
- إذا لم تجد الإجابة في Context، اكتب بالحرف: "مش موجود في المستند".
- لا تؤلف أو تستخدم معلومات خارجية.
"""

app = FastAPI(title="W8D1 RAG Assistant")


class AskRequest(BaseModel):
    question: str


class SourceItem(BaseModel):
    source: str
    page: int | str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceItem]
    status: str  # "answered" أو "not_found"


def get_collection():
    if not os.path.exists(CHROMA_PATH):
        raise RuntimeError("قاعدة البيانات غير مهيأة بعد. شغّل ingest.py أولاً.")
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_collection(name=COLLECTION_NAME)


def generate_answer(system_prompt: str, user_prompt: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("خدمة الذكاء الاصطناعي غير مهيأة حالياً (مفتاح API غير مضبوط).")

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.1,
            ),
        )
        text = (response.text or "").strip()
        if not text:
            raise RuntimeError("لم يقم نموذج الذكاء الاصطناعي بإرجاع رد.")
        return text
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(f"تعذر الحصول على رد من نموذج الذكاء الاصطناعي حالياً: {exc}") from exc


@app.post("/ask", response_model=AskResponse)
def ask_endpoint(payload: AskRequest):
    question = (payload.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="من فضلك اكتب سؤالاً غير فارغ.")

    try:
        collection = get_collection()
        results = collection.query(query_texts=[question], n_results=TOP_K)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"تعذر الوصول إلى قاعدة المعرفة: {exc}") from exc

    docs = results["documents"][0] if results.get("documents") and results["documents"][0] else []
    metas = results["metadatas"][0] if results.get("metadatas") and results["metadatas"][0] else []
    dists = results["distances"][0] if results.get("distances") and results["distances"][0] else []

    filtered_pairs = []
    for doc, meta, dist in zip(docs, metas, dists):
        if dist is None or float(dist) <= MAX_DISTANCE_THRESHOLD:
            filtered_pairs.append((doc, meta))

    if not filtered_pairs:
        return AskResponse(
            answer="مش موجود في المستند",
            sources=[],
            status="not_found",
        )

    context_blocks = []
    unique_sources = []
    seen = set()

    for i, (doc, meta) in enumerate(filtered_pairs, start=1):
        src = str(meta.get("source", "غير معروف"))
        page = meta.get("page", "?")
        context_blocks.append(f"[مقطع {i} | ملف: {src} | صفحة: {page}]\n{doc}")
        key = (src, str(page))
        if key not in seen:
            seen.add(key)
            unique_sources.append(SourceItem(source=src, page=page))

    user_prompt = (
        f"Context:\n" + "\n\n".join(context_blocks) + "\n\n"
        f"السؤال:\n{question}"
    )

    try:
        llm_reply = generate_answer(SYSTEM_PROMPT, user_prompt)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if "مش موجود في المستند" in llm_reply:
        return AskResponse(
            answer="مش موجود في المستند",
            sources=[],
            status="not_found",
        )

    return AskResponse(
        answer=llm_reply,
        sources=unique_sources,
        status="answered",
    )


@app.get("/", response_class=HTMLResponse)
def ui_home():
    return """
    <!DOCTYPE html>
    <html lang="ar" dir="rtl">
    <head>
      <meta charset="UTF-8" />
      <title>مساعد المستندات (RAG)</title>
      <style>
        body { font-family: Arial, sans-serif; max-width: 720px; margin: 40px auto; padding: 0 16px; background: #f7f8fa; }
        .card { background: #fff; padding: 24px; border-radius: 12px; box-shadow: 0 2px 10px rgba(0,0,0,0.06); }
        textarea { width: 100%; height: 90px; padding: 10px; font-size: 15px; border-radius: 8px; border: 1px solid #ccc; }
        button { margin-top: 12px; padding: 10px 22px; font-size: 15px; background: #1f6feb; color: #fff; border: none; border-radius: 8px; cursor: pointer; }
        button:hover { background: #1558c0; }
        .result { margin-top: 20px; padding: 16px; border-radius: 8px; background: #eef4ff; display: none; }
        .error { background: #ffeaea; color: #9b1c1c; }
        .meta { margin-top: 10px; font-size: 14px; color: #333; }
      </style>
    </head>
    <body>
      <div class="card">
        <h2>اسأل عن محتوى المستند</h2>
        <textarea id="question" placeholder="اكتب سؤالك هنا..."></textarea>
        <br />
        <button onclick="sendQuestion()">اسأل</button>
        <div id="box" class="result"></div>
      </div>
      <script>
        async function sendQuestion() {
          const q = document.getElementById("question").value;
          const box = document.getElementById("box");
          box.style.display = "block";
          box.className = "result";
          box.innerHTML = "جاري البحث...";
          try {
            const res = await fetch("/ask", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ question: q })
            });
            const data = await res.json();
            if (!res.ok) {
              box.className = "result error";
              box.innerHTML = data.detail || "حدث خطأ.";
              return;
            }
            const srcs = (data.sources || []).map(s => `${s.source} (صفحة ${s.page})`).join("، ") || "لا يوجد";
            box.innerHTML = `
              <div><strong>الحالة:</strong> ${data.status}</div>
              <div style="margin-top:8px;"><strong>الإجابة:</strong><br/>${data.answer}</div>
              <div class="meta"><strong>المصادر:</strong> ${srcs}</div>
            `;
          } catch (e) {
            box.className = "result error";
            box.innerHTML = "تعذر الاتصال بالخادم.";
          }
        }
      </script>
    </body>
    </html>
    """
