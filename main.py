import io
import os
import uuid
import zipfile
import xml.etree.ElementTree as ET
import fitz
import requests
import numpy as np

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="KnowWise AI Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://project-yvt8s.vercel.app",
        "https://project-xpma1.vercel.app",
        "http://localhost:8080",  # for testing in TrebEdit
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID")
API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN")

EMBED_MODEL = "@cf/baai/bge-m3"
CHAT_MODEL = "@cf/qwen/qwen3.8-27b"

documents = {}


def cloudflare_request(model, data):
    if not ACCOUNT_ID or not API_TOKEN:
        raise HTTPException(500, "Cloudflare credentials are missing.")

    url = ("https://api.cloudflare.com/client/v4/accounts/"
           + ACCOUNT_ID + "/ai/run/" + model)

    try:
        response = requests.post(
            url,
            headers={"Authorization": "Bearer " + API_TOKEN},
            json=data,
            timeout=120,
        )
        result = response.json()
    except (requests.RequestException, ValueError):
        raise HTTPException(502, "Could not reach Cloudflare AI.")

    if response.status_code != 200 or not result.get("success", False):
        print("Cloudflare error:", response.text[:500])  # see Render logs
        raise HTTPException(502, "Cloudflare AI request failed.")

    return result.get("result", {})


def get_embeddings(texts):
    vectors = cloudflare_request(EMBED_MODEL, {"text": texts}).get("data")
    if not vectors:
        raise HTTPException(502, "Embedding generation failed.")
    return np.array(vectors, dtype="float32")


def split_text(text, size=1000, overlap=200):
    chunks = []
    for start in range(0, len(text), size - overlap):
        chunk = text[start:start + size].strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def read_docx(data):
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        if z.getinfo("word/document.xml").file_size > 20 * 1024 * 1024:
            raise ValueError("too large")
        root = ET.fromstring(z.read("word/document.xml"))
    return "\n".join(
        "".join(t.text or "" for t in p.iter(ns + "t"))
        for p in root.iter(ns + "p")
    )


@app.get("/")
def home():
    return {"message": "KnowWise AI backend is running!"}


@app.post("/upload")
def upload_pdf(file: UploadFile = File(...)):
    name = file.filename.lower()
    if not name.endswith((".pdf", ".docx")):
        raise HTTPException(400, "Only PDF and .docx files are supported.")

    pdf_bytes = file.file.read()
    if len(pdf_bytes) > 10 * 1024 * 1024:
        raise HTTPException(400, "File must be smaller than 10 MB.")

    try:
        if name.endswith(".docx"):
            texts = [read_docx(pdf_bytes)]
        else:
            pdf = fitz.open(stream=pdf_bytes, filetype="pdf")
            texts = [page.get_text() for page in pdf]
            pdf.close()
    except Exception:
        raise HTTPException(400, "Could not read this file.")

    chunks, pages = [], []
    for number, text in enumerate(texts, 1):
        for chunk in split_text(text):
            chunks.append(chunk)
            pages.append(None if name.endswith(".docx") else number)

    if not chunks:
        raise HTTPException(400, "No readable text found in this file.")

    all_vectors = []
    for i in range(0, len(chunks), 16):
        all_vectors.extend(get_embeddings(chunks[i:i + 16]))

    vectors = np.array(all_vectors, dtype="float32")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)

    filename = str(uuid.uuid4())
    documents[filename] = {
        "chunks": chunks,
        "pages": pages,
        "vectors": vectors / np.maximum(norms, 1e-12),
        "original_name": file.filename,
    }

    return {
        "filename": filename,
        "pages": None if name.endswith(".docx") else len(texts),
        "message": "File uploaded and indexed successfully.",
    }


class Question(BaseModel):
    filename: str
    question: str


@app.post("/ask-uploaded")
def ask_uploaded(data: Question):
    if data.filename not in documents:
        raise HTTPException(404, "PDF not found. Please upload it again.")

    question = data.question.strip()
    if not question:
        raise HTTPException(400, "Please enter a question.")

    document = documents[data.filename]
    query = get_embeddings([question])[0]
    query = query / max(float(np.linalg.norm(query)), 1e-12)
    order = np.argsort(document["vectors"] @ query)[::-1]
    total = len(document["chunks"])
    if total <= 20:
        best = list(range(total))  # short file: read all of it
    else:
        best = sorted({0, 1, *order[:8]})  # opening + best matches

    context = "\n\n".join(
        f"[Page {document['pages'][i] or 'unknown'}]\n{document['chunks'][i]}"
        for i in best
    )

    result = cloudflare_request(CHAT_MODEL, {
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are KnowWise AI, a research assistant. Answer "
                    "using only the provided PDF context. If the answer "
                    "is not there, say the document does not provide it. "
                    "Do not invent facts."
                ),
            },
            {
                "role": "user",
                "content": f"PDF CONTEXT:\n{context}\n\nQUESTION:\n{question}",
            },
        ],
        "reasoning_effort": "low",
        "max_completion_tokens": 2000,
        "temperature": 0.2,
    })

    choices = result.get("choices") or [{}]
    answer = (choices[0].get("message") or {}).get("content") or result.get("response")
    if not answer:
        raise HTTPException(502, "AI did not return an answer.")

    return {
        "answer": answer,
        "source": document["original_name"],
        "sources": [
            {"page": document["pages"][i], "text": document["chunks"][i][:250]}
            for i in order[:3]
        ],
    }
