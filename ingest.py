import glob
import os
from dotenv import load_dotenv
import chromadb
from pypdf import PdfReader

load_dotenv()

CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "w8d1_rag_docs")
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80


def find_pdf() -> str:
    pdfs = sorted(glob.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError("ضع ملف PDF واحداً على الأقل في مجلد التطبيق قبل تشغيل ingest.py.")
    return pdfs[0]


def extract_pages(pdf_path: str) -> list[tuple[int, str]]:
    reader = PdfReader(pdf_path)
    pages = []
    for page_num, page in enumerate(reader.pages, start=1):
        cleaned = " ".join((page.extract_text() or "").split())
        if cleaned:
            pages.append((page_num, cleaned))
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


def main():
    pdf_path = find_pdf()
    source_name = os.path.basename(pdf_path)
    pages = extract_pages(pdf_path)

    ids, documents, metadatas = [], [], []
    idx = 0
    for page_num, text in pages:
        for piece in chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP):
            ids.append(f"doc_{idx}")
            documents.append(piece)
            metadatas.append({"source": source_name, "page": page_num, "chunk_index": idx})
            idx += 1

    client = chromadb.PersistentClient(path=CHROMA_PATH)
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(name=COLLECTION_NAME)
    collection.add(ids=ids, documents=documents, metadatas=metadatas)
    print(f"تمت الفهرسة بنجاح: {len(documents)} مقطعاً من '{source_name}' في '{CHROMA_PATH}'.")


if __name__ == "__main__":
    main()
