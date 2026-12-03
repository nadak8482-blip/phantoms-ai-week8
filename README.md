# phantoms-ai-week8
# [Phantoms | W8D1] تطبيق RAG جاهز للاستخدام

## تشغيل التطبيق في 4 خطوات
1. ثبّت المكتبات المطلوبة:
   `py -3.12 -m pip install fastapi uvicorn chromadb pypdf google-genai python-dotenv`
2. أنشئ ملف `.env` وضع فيه `GEMINI_API_KEY` (لا يُرفع إلى GitHub).
3. نفّذ الفهرسة مرة واحدة على ملف الـ PDF:
   `py -3.12 ingest.py`
4. شغّل الخادم وافتح المتصفح على `http://127.0.0.1:8000`:
   `py -3.12 -m uvicorn app:app --reload`

## لقطة شاشة للواجهة (Screenshot)
![واجهة التطبيق](./screenshot.png)

## ملاحظات تجربة شخص غير مبرمج (في سطرين)
جرّب التطبيق شخص من غير خلفية برمجية دون شرح مسبق، ولاحظ أنه لم يدرك أن الفهرسة تتم مسبقاً عبر `ingest.py` لو أراد تغيير الملف، كما فضّل رؤية أمثلة أسئلة جاهزة فوق خانة الكتابة.

## رابط الـ Repository
`<ضع رابط الـ Repo هنا>`
