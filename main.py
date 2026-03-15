from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from langchain_google_genai import GoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import CommaSeparatedListOutputParser
from dotenv import load_dotenv
import os

# ─── Load Environment ────────────────────────────────────────────────────────
load_dotenv("myenv.env")

HF_TOKEN   = os.getenv("HF_TOKEN")
gemini_key = os.getenv("GEMINI_KEY")

# ─── Model & DB Initialization ───────────────────────────────────────────────
embed_model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    use_auth_token=HF_TOKEN
)

chroma_client = chromadb.Client(
    Settings(persist_directory="vectordb", is_persistent=True)
)
collection = chroma_client.get_collection("rag_collection")

model = GoogleGenerativeAI(model="gemini-2.5-flash", temperature=0, api_key=gemini_key)

# ─── Source Registry ─────────────────────────────────────────────────────────
SOURCES = {
    0: None,   # 0 = All sources (no filter)
    1: "خارطة _الطوائف.docx",
    2: "تاريخ_فلسطين_الحديث.pdf",
}

SOURCE_LABELS = {
    0: "كل المصادر",
    1: "خارطة الطوائف",
    2: "تاريخ فلسطين الحديث",
}

# ─── FastAPI App ──────────────────────────────────────────────────────────────
app = FastAPI(
    title="RAG Question Answering API",
    description="Arabic RAG about Bane-Israel",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve the static frontend
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")

# ─── Schemas ──────────────────────────────────────────────────────────────────
class QuestionRequest(BaseModel):
    question: str
    source: int = 0   # default = all sources


class SourceItem(BaseModel):
    id: int
    label: str


class AnswerResponse(BaseModel):
    answer: str
    source_used: str
    chunks_retrieved: int


# ─── Helper Functions ─────────────────────────────────────────────────────────
def get_context(question: str, source: int):
    question_embedding = embed_model.encode([question]).tolist()

    keyword_prompt = ChatPromptTemplate.from_template(
        "Extract at max the 3 most important search keywords from this question: {question}. "
        "Return only the words separated by commas."
    )
    keyword_chain = keyword_prompt | model | CommaSeparatedListOutputParser()
    keywords = keyword_chain.invoke({"question": question})

    where_doc_filter = None
    if keywords:
        if len(keywords) == 1:
            where_doc_filter = {"$contains": keywords[0]}
        else:
            where_doc_filter = {"$or": [{"$contains": k.strip()} for k in keywords]}

    source_name = SOURCES.get(source)

    if source_name:
        results = collection.query(
            query_embeddings=question_embedding,
            n_results=4,
            where_document=where_doc_filter,
            where={"source": source_name},
        )
    else:
        results = collection.query(
            query_embeddings=question_embedding,
            n_results=5,
            where_document=where_doc_filter,
        )

    return results


def build_answer(context, question: str) -> str:
    system_msg = """
أنت متخصص في تاريخ بني إسرائيل منذ نشأتهم وحتى التاريخ المعاصر لمساعدة الناس في معلومات تبدو للوهلة الأولى بديهية وبعضها يبدو غامضة
استخدم هذه البيانات للرد على الأسئلة
لا تستخدم معلومات من خارج المصدر المتوفر لديك
{context} 
"""
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_msg),
        ("user", "{question}"),
    ])

    chain = (
        {"question": lambda x: x["question"], "context": lambda x: x["context"]}
        | prompt
        | model
    )

    return chain.invoke({"question": question, "context": context})


# ─── Endpoints ────────────────────────────────────────────────────────────────

# 1. Serve the frontend
@app.get("/", response_class=FileResponse)
async def serve_frontend():
    """Serve the HTML frontend."""
    return FileResponse("static/index.html")


# 2. List available sources (populates the dropdown)
@app.get("/sources", response_model=list[SourceItem])
async def list_sources():
    """Return the list of available sources for the dropdown."""
    return [{"id": k, "label": v} for k, v in SOURCE_LABELS.items()]


# 3. Ask a question (core RAG endpoint)
@app.post("/ask", response_model=AnswerResponse)
async def ask_question(body: QuestionRequest):
    """
    Accept a question and an optional source filter,
    retrieve relevant context from ChromaDB, and return a Gemini-powered answer.
    """
    if not body.question.strip():
        raise HTTPException(status_code=422, detail="Question cannot be empty.")

    if body.source not in SOURCES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid source id. Valid values: {list(SOURCES.keys())}",
        )

    context = get_context(body.question, body.source)
    docs = context.get("documents", [[]])
    chunks_count = len(docs[0]) if docs else 0

    final_answer = build_answer(context=docs, question=body.question)

    return AnswerResponse(
        answer=final_answer,
        source_used=SOURCE_LABELS.get(body.source, "غير محدد"),
        chunks_retrieved=chunks_count,
    )


# 4. Health check
@app.get("/health")
async def health_check():
    """Simple liveness probe."""
    return {"status": "ok", "model": "gemini-2.5-flash-lite"}