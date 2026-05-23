from fastapi import FastAPI, UploadFile, File
import shutil
import os
from pypdf import PdfReader

from dotenv import load_dotenv
load_dotenv()

from langchain_text_splitters import CharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

# =========================
# APP INIT
# =========================
app = FastAPI()

UPLOAD_FOLDER = "uploads"
DB_FOLDER = "chroma_db"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# =========================
# EMBEDDINGS
# =========================
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# =========================
# VECTOR DB (CHROMA)
# =========================
db = Chroma(
    persist_directory=DB_FOLDER,
    embedding_function=embedding
)

# =========================
# LLM (CORRECT FLAN-T5 SETUP)
# =========================
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

model_name = "google/flan-t5-base"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

def generate_answer(prompt: str):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)

    outputs = model.generate(
        **inputs,
        max_new_tokens=256
    )

    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# =========================
# HOME
# =========================
@app.get("/")
def home():
    return {"message": "Smart RAG Analyzer Running 🚀"}

# =========================
# UPLOAD PDF
# =========================
@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):

    try:
        file_path = os.path.join(UPLOAD_FOLDER, file.filename)

        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        reader = PdfReader(file_path)

        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"

        text = text.strip()

        if not text:
            return {"error": "No text found in PDF"}

        # =========================
        # CHUNKING
        # =========================
        splitter = CharacterTextSplitter(
            separator="\n",
            chunk_size=400,
            chunk_overlap=80
        )

        raw_chunks = splitter.split_text(text)

        chunks = [c.strip() for c in raw_chunks if len(c.strip()) > 30]

        docs = [
            Document(
                page_content=chunk,
                metadata={"source": file.filename}
            )
            for chunk in chunks
        ]

        db.add_documents(docs)

        return {
            "message": "PDF uploaded successfully",
            "chunks_created": len(chunks)
        }

    except Exception as e:
        return {"error": str(e)}

# =========================
# ASK QUESTION (RAG FIXED)
# =========================
@app.get("/ask")
def ask_question(question: str):

    docs = db.similarity_search(question, k=4)

    if not docs:
        return {"answer": "Not found in document"}

    context = "\n".join(
        list(dict.fromkeys([d.page_content for d in docs]))
    )

    prompt = f"""
Answer ONLY from the context.

If not found, say "Not found in document".

Context:
{context}

Question: {question}

Answer in short bullet points:
"""

    answer = generate_answer(prompt)

    return {
        "question": question,
        "answer": answer
    }
    # python -m uvicorn app:app --reload 
