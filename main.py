
import os
import uuid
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
        "https://knowwiseai.vercel.app"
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
        raise HTTPException(
            status_code=500,
            detail="Cloudflare credentials are missing."
        )

    url = (
        "https://api.cloudflare.com/client/v4/accounts/"
        + ACCOUNT_ID
        + "/ai/run/"
        + model
    )

    response = requests.post(
        url,
        headers={
            "Authorization": "Bearer " + API_TOKEN
        },
        json=data,
        timeout=120
    )

    if response.status_code != 200:
        raise HTTPException(
            status_code=502,
            detail="Cloudflare AI request failed: "
            + response.text[:500]
        )

    result = response.json()

    if not result.get("success", False):
        raise HTTPException(
            status_code=502,
            detail="Cloudflare AI returned an error."
        )

    return result.get("result", {})


def get_embeddings(texts):
    result = cloudflare_request(
        EMBED_MODEL,
        {"text": texts}
    )

    vectors = result.get("data")

    if not vectors:
        raise HTTPException(
            status_code=502,
            detail="Embedding generation failed."
        )

    return np.array(vectors, dtype="float32")


def split_text(text, size=1000, overlap=200):
    chunks = []
    start = 0

    while start < len(text):
        chunk = text[start:start + size].strip()

        if chunk:
            chunks.append(chunk)

        start += size - overlap

    return chunks


@app.get("/")
def home():
    return {
        "message": "KnowWise AI backend is running!"
    }


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported."
        )

    pdf_bytes = await file.read()

    if len(pdf_bytes) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail="PDF must be smaller than 10 MB."
        )

    try:
        pdf = fitz.open(
            stream=pdf_bytes,
            filetype="pdf"
        )

        text = "\n".join(
            page.get_text() for page in pdf
        )

        pdf.close()

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Could not read this PDF."
        )

    if not text.strip():
        raise HTTPException(
            status_code=400,
            detail="No readable text found in PDF."
        )

    chunks = split_text(text)

    all_vectors = []

    for i in range(0, len(chunks), 16):
        batch = chunks[i:i + 16]
        vectors = get_embeddings(batch)
        all_vectors.extend(vectors)

    vectors = np.array(all_vectors, dtype="float32")

    norms = np.linalg.norm(
        vectors, axis=1, keepdims=True
    )

    vectors = vectors / np.maximum(norms, 1e-12)

    filename = str(uuid.uuid4())

    documents[filename] = {
        "chunks": chunks,
        "vectors": vectors,
        "original_name": file.filename
    }

    return {
        "filename": filename,
        "message": "PDF uploaded and indexed successfully."
    }


class Question(BaseModel):
    filename: str
    question: str


@app.post("/ask-uploaded")
def ask_uploaded(data: Question):

    if data.filename not in documents:
        raise HTTPException(
            status_code=404,
            detail="PDF not found. Please upload it again."
        )

    question = data.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Please enter a question."
        )

    document = documents[data.filename]

    query_vector = get_embeddings([question])

    query_vector = query_vector / max(
        float(np.linalg.norm(query_vector[0])),
        1e-12
    )

    scores = document["vectors"] @ query_vector[0]

    best_indices = np.argsort(scores)[-4:][::-1]

    context = "\n\n".join(
        document["chunks"][i]
        for i in best_indices
    )

    messages = [
        {
            "role": "system",
            "content": (
                "You are KnowWise AI, an intelligent research "
                "assistant. Answer using only the provided PDF "
                "context. If the answer is not present, clearly "
                "say that the document does not provide the answer. "
                "Do not invent facts."
            )
        },
        {
            "role": "user",
            "content": (
                "PDF CONTEXT:\n"
                + context
                + "\n\nQUESTION:\n"
                + question
            )
        }
    ]

    result = cloudflare_request(
        CHAT_MODEL,
        {
            "messages": messages,
            "max_completion_tokens": 500,
            "temperature": 0.2
        }
    )

    answer = result.get("response")

    if not answer:
        raise HTTPException(
            status_code=502,
            detail="AI did not return an answer."
        )

    return {
        "answer": answer,
        "source": document["original_name"]
    }
