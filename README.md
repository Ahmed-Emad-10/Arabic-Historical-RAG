# Arabic Historical Q&A System
> A Full-Stack RAG Pipeline for Arabic Historical Research

A Retrieval-Augmented Generation (RAG) application that accepts Arabic questions, retrieves semantically relevant document chunks from a ChromaDB vector store, and generates grounded answers via Google Gemini — served through a FastAPI backend with a responsive RTL Arabic web interface.

---

## Features

- 🔍 **Semantic Search** — Multilingual sentence transformer embeds queries and retrieves the most relevant chunks from the vector store
- 🤖 **LLM-Powered Answers** — Google Gemini generates accurate, context-grounded responses in Arabic
- 📂 **Multi-Source Filtering** — Query across all documents or filter by a specific source via a dropdown
- 🌐 **Arabic-First UI** — Fully RTL responsive web interface built with HTML, CSS, and JS
- ⚡ **FastAPI Backend** — Clean REST API with 4 endpoints and automatic Swagger docs

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11 |
| Backend | FastAPI · Uvicorn |
| Vector Store | ChromaDB |
| Embeddings | Sentence Transformers (`paraphrase-multilingual-MiniLM-L12-v2`) |
| LLM | Google Gemini 2.5 Flash via LangChain |
| Frontend | HTML · CSS · JavaScript (vanilla) |

---

## Project Structure

```
Rag_Project/
├── main.py              # FastAPI application & RAG logic
├── ingest.py            # Script to build the vector database from source documents
├── myenv.env            # Environment variables (not committed)
├── requirements.txt     # Python dependencies
├── vectordb/            # Persistent ChromaDB vector store (pre-built, included in repo)
└── static/
    └── index.html       # Arabic RTL web interface
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Serves the web interface |
| `GET` | `/sources` | Returns available document sources for the dropdown |
| `POST` | `/ask` | Accepts a question + source, returns a generated answer |
| `GET` | `/health` | Liveness check |

### Example `/ask` Request

```json
POST /ask
{
  "question": "من هم بنو إسرائيل؟",
  "source": 1
}
```

### Example Response

```json
{
  "answer": "...",
  "source_used": "خارطة الطوائف",
  "chunks_retrieved": 4
}
```

---

## Vector Database

You have two options to set up the vector database:

**Option A — Use the pre-built database (recommended)**
The `vectordb/` folder is included in the repository and ready to use. No extra steps needed — just clone the repo and run the app.

**Option B — Build it yourself**
If you want to re-index the documents from scratch, run:

```bash
python ingest.py
```

This will process the source documents and populate a fresh `vectordb/` folder with the ChromaDB collection.

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Ahmed-Emad-10/Arabic-Historical-RAG
cd your-repo-name
```

### 2. Create and activate a virtual environment

```bash
python -m venv ragenv
ragenv\Scripts\activate      # Windows
# source ragenv/bin/activate  # macOS / Linux
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up environment variables

Create a file named `myenv.env` in the project root:

```env
HF_TOKEN=your_huggingface_token
GOOGLE_KEY=your_google_gemini_api_key
```

### 5. Run the application

```bash
uvicorn main:app --reload
```

Then open your browser at **http://localhost:8000**

---

## Usage

1. Type your question in Arabic in the text box
2. Select a source from the dropdown (or choose *كل المصادر* for all sources)
3. Click **ابحث عن إجابة** or press `Ctrl + Enter`
4. The answer appears below along with the source used and number of chunks retrieved

---

## Notes

- The `vectordb/` folder is included in the repo — use it directly or rebuild it with `ingest.py`
- The `myenv.env` file is excluded from version control — never commit your API keys
- Swagger UI is available at **http://localhost:8000/docs**
