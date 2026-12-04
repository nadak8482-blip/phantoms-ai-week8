import os
from dotenv import load_dotenv
import chromadb
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware, HTTPException
from fastapi.responses import HTMLResponse
from google import genai
from pydantic import BaseModel

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "w8d1_rag_docs")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY غير موجود في ملف .env")

app = FastAPI(title="W8D1 RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
gemini_client = genai.Client(api_key=GEMINI_API_KEY)
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)


class AskRequest(BaseModel):
    question: str
    top_k: int = 4


HTML_PAGE = """<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>مساعد المستندات الذكي (RAG)</title>
  <style>
    body {
      font-family: Tahoma, Arial, sans-serif;
      background: #f4f6f9;
      margin: 0;
      padding: 24px;
      color: #1f2937;
    }
    .container {
      max-width: 820px;
      margin: auto;
      background: #ffffff;
      border-radius: 12px;
      padding: 24px;
      box-shadow: 0 4px 16px rgba(0, 0, 0, 0.06);
    }
    h1 {
      margin-top: 0;
      font-size: 22px;
      color: #111827;
    }
    .row {
      display: flex;
      gap: 12px;
      margin-bottom: 14px;
      align-items: center;
    }
    textarea {
      width: 100%;
      min-height: 95px;
      padding: 12px;
      border: 1px solid #d1d5db;
      border-radius: 8px;
      font-size: 15px;
      box-sizing: border-box;
      resize: vertical;
    }
    input[type="number"] {
      width: 75px;
      padding: 8px;
      border: 1px solid #d1d5db;
      border-radius: 8px;
      font-size: 14px;
    }
    button {
      background: #2563eb;
      color: #fff;
      border: none;
      padding: 11px 22px;
      border-radius: 8px;
      font-size: 15px;
      cursor: pointer;
    }
    button:hover {
      background: #1d4ed8;
    }
    button:disabled {
      background: #93c5fd;
      cursor: not-allowed;
    }
    .card {
      margin-top: 20px;
      padding: 16px;
      border-radius: 10px;
      background: #f9fafb;
      border: 1px solid #e5e7eb;
    }
    .answer {
      white-space: pre-wrap;
      line-height: 1.7;
      font-size: 15px;
    }
    .sources {
      margin-top: 14px;
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }
    .badge {
      background: #e0e7ff;
      color: #1e40af;
      padding: 5px 10px;
      border-radius: 999px;
      font-size: 13px;
    }
    .error {
      color: #b91c1c;
      background: #fef2f2;
      border-color: #fecaca;
    }
  </style>
</head>
<body>
  <div class="container">
    <h1>اسأل مستنداتك (Local RAG)</h1>
    <textarea id="question" placeholder="اكتب سؤالك هنا بالعربية أو الإنجليزية..."></textarea>
    <div class="row" style="margin-top: 12px;">
      <label for="topK">عدد المقاطع (top_k):</label>
      <input id="topK" type="number" min="1" max="10" value="4" />
      <button id="askBtn" onclick="sendQuestion()">إرسال السؤال</button>
    </div>
    <div id="resultBox"></div>
  </div>

  <script>
    async function sendQuestion() {
      const qInput = document.getElementById("question");
      const topKInput = document.getElementById("topK");
      const btn = document.getElementById("askBtn");
      const box = document.getElementById("resultBox");

      const question = qInput.value.trim();
      const top_k = parseInt(topKInput.value, 10) || 4;

      if (!question) {
        box.innerHTML = '<div class="card error">من فضلك اكتب سؤالاً أولاً.</div>';
        return;
      }

      btn.disabled = true;
      btn.textContent = "جاري البحث والإجابة...";
      box.innerHTML = '<div class="card">جاري استرجاع المعلومات من قاعدة البيانات...</div>';

      try {
        const res = await fetch("/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question, top_k })
        });
        const data = await res.json();

        if (!res.ok) {
          throw new Error(data.detail || "حدث خطأ أثناء معالجة الطلب");
        }

        const sourcesHtml = (data.sources || [])
          .map(s => `<span class="badge">${s.source} — صفحة ${s.page}</span>`)
          .join("");

        box.innerHTML = `
          <div class="card">
            <strong>الإجابة:</strong>
            <div class="answer" style="margin-top: 8px;">${escapeHtml(data.answer || "")}</div>
            <div style="margin-top: 14px;"><strong>المصادر:</strong></div>
            <div class="sources">${sourcesHtml || "<span>لا توجد مصادر</span>"}</div>
          </div>
        `;
      } catch (err) {
        box.innerHTML = `<div class="card error">خطأ: ${escapeHtml(err.message)}</div>`;
      } finally {
        btn.disabled = false;
        btn.textContent = "إرسال السؤال";
      }
    }

    function escapeHtml(text) {
      return text
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def home():
    return HTML_PAGE


@app.get("/health")
def health():
    return {"status": "ok", "chunks_count": collection.count()}


@app.post("/ask")
def ask_question(req: AskRequest):
    q = req.question.strip()
    if not q:
        raise HTTPException(status_code=400, detail="السؤال فارغ.")

    try:
        results = collection.query(query_texts=[q], n_results=max(1, min(req.top_k, 10)))
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]

        if not docs:
            return {"answer": "لا توجد معلومات كافية في الملفات المفهرسة.", "sources": []}

        context_blocks = []
        sources = []
        for idx, (doc, meta) in enumerate(zip(docs, metas), start=1):
            src = meta.get("source", "unknown")
            page = meta.get("page", "?")
            context_blocks.append(f"[مصدر {idx} | {src} | صفحة {page}]\n{doc}")
            sources.append({"source": src, "page": page})

        context_text = "\n\n".join(context_blocks)
        prompt = (
            "أجب عن السؤال بدقة اعتماداً على السياق المرفق فقط. "
            "إذا لم تجد الإجابة في السياق فقل بوضوح إن المعلومة غير متوفرة في المستند.\n\n"
            f"السياق:\n{context_text}\n\n"
            f"السؤال: {q}"
        )

        response = gemini_client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
        )
        return {"answer": response.text, "sources": sources}
    except Exception as e:
        print("ASK_ERROR:", repr(e))
        raise HTTPException(status_code=500, detail=f"خطأ أثناء المعالجة: {e}")
