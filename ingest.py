import os
import base64
from dotenv import load_dotenv
from mistralai import Mistral
from docx import Document
import chromadb
from chromadb.config import Settings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from uuid import uuid4


# ======================
# Load Environment
# ======================
load_dotenv(dotenv_path="myenv.env")

MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
HF_TOKEN = os.getenv("HF_TOKEN")


mistral_client = Mistral(api_key=MISTRAL_API_KEY)

# ======================
# OCR PDF using base64
# ======================
def ocr_pdf_base64(file_path):

    with open(file_path, "rb") as f:
        pdf_bytes = f.read()

    b64 = base64.b64encode(pdf_bytes).decode("utf-8")

    response = mistral_client.ocr.process(
        model="mistral-ocr-latest",
        document={
            "type": "document_url",
            "document_url": f"data:application/pdf;base64,{b64}"
        }
    )

    pages = []

    for i, page in enumerate(response.pages):

        pages.append({
            "text": page.markdown,
            "metadata": {
                "source": os.path.basename(file_path),
                "page": i + 1
            }
        })

    return pages


# ======================
# Load DOCX
# ======================
def load_docx(file_path):

    doc = Document(file_path)
    text = "\n".join([p.text for p in doc.paragraphs])

    pages = []

    for i, para in enumerate(text.split("خارطة الطوائف")):

        if para.strip():

            pages.append({
                "text": para,
                "metadata": {
                    "source": os.path.basename(file_path),
                    "paragraph": i + 170
                }
            })

    return pages

# ======================
# Recursive Chunking
# ======================
def chunk_documents(pages):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    chunks = []

    for page in pages:

        split_texts = splitter.split_text(page["text"])

        for chunk in split_texts:

            chunks.append({
                "text": chunk,
                "metadata": page["metadata"]
            })

    return chunks

# ======================
# HuggingFace Embedding Model
# ======================
embed_model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    use_auth_token=HF_TOKEN  # Important
)


def embed_chunks(chunks):

    texts = [c["text"] for c in chunks]

    embeddings = embed_model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True
    )

    return embeddings.tolist()


# ======================
# Store in Chroma
# ======================
def store_in_chroma(chunks, embeddings):

    chroma_client = chromadb.Client(
        Settings(persist_directory="vectordb", is_persistent=True)
    )

    collection = chroma_client.get_or_create_collection("rag_collection")

    ids = [str(uuid4()) for _ in chunks]

    documents = [c["text"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print("Stored successfully in vectordb/")

# ======================
# MAIN
# ======================
if __name__ == "__main__":
    all_pages = []

for file in os.listdir("data"):

    path = os.path.join("data", file)

    if file.endswith(".pdf"):

        print(f"OCR processing {file}")
        pages = ocr_pdf_base64(path)
        all_pages.extend(pages)

    elif file.endswith(".docx"):

        print(f"Loading {file}")
        pages = load_docx(path)
        all_pages.extend(pages)

print("Chunking...")
chunks = chunk_documents(all_pages)

print("Embedding...")
embeddings = embed_chunks(chunks)

print("Storing...")
store_in_chroma(chunks, embeddings)