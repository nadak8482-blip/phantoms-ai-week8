import requests

WEBHOOK_URL = "http://localhost:5678/webhook/rag-ask"

TEST_QUESTIONS = [
    "اكتب هنا سؤال 1 موجود في المستند",
    "اكتب هنا سؤال 2 موجود في المستند",
    "اكتب هنا سؤال 3 موجود في المستند",
    "ما هو سعر اشتراك القمر الصناعي المريخي لعام 2030؟",
    "من هو مخترع آلة السفر عبر الزمن في هذا الملف؟",
]


def main():
    for idx, q in enumerate(TEST_QUESTIONS, start=1):
        try:
            resp = requests.post(WEBHOOK_URL, json={"question": q}, timeout=35)
            data = resp.json()
        except Exception as exc:
            data = {"status": "request_failed", "error": str(exc)}

        print(f"Q{idx}: {q}")
        print(f"  Status: {data.get('status')}")
        print(f"  Response: {data}")
        print("-" * 60)


if __name__ == "__main__":
    main()
