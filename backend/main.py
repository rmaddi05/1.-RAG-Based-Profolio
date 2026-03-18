import os
import time
from typing import List, Optional
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from rag_engine import RAGEngine
from backend.config import config

# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="RAG Pipeline API - Ritik Kumar Maddi",
    description="Ask questions about Ritik's resume, skills, and projects.",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Init ────────────────────────────────────────────────────────────────────────
print("Starting RAG Engine...")
rag = RAGEngine()
print("Ready.")

# ── Models ──────────────────────────────────────────────────────────────────────
class QueryRequest(BaseModel):
    question: str

class IndexRequest(BaseModel):
    texts: List[str]
    sources: Optional[List[str]] = None

# ── Routes ──────────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return {
        "name": "RAG Pipeline - Ritik Kumar Maddi",
        "version": "2.0.0",
        "llm": config.CLAUDE_MODEL,
        "embeddings": config.EMBEDDING_MODEL,
        "docs": "/docs"
    }

@app.get("/api/health")
async def health():
    stats = rag.get_stats()
    return {
        "status": "healthy",
        "timestamp": time.time(),
        "index_loaded": stats["vector_store_stats"]["index_loaded"],
        "chunk_count": stats["vector_store_stats"]["chunk_count"],
        "total_queries": stats["pipeline_stats"]["total_queries"],
        "llm_model": config.CLAUDE_MODEL,
        "embedding_model": config.EMBEDDING_MODEL
    }

@app.post("/api/query")
async def query(request: QueryRequest):
    """Run the full RAG pipeline - returns answer + sources + step metrics."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    result = rag.query(request.question)

    if "error" in result:
        raise HTTPException(status_code=503, detail=result["error"])

    return result

@app.post("/api/index")
async def build_index(request: IndexRequest):
    """Build FAISS index from text array."""
    if not request.texts:
        raise HTTPException(status_code=400, detail="No texts provided")

    metadatas = [{"source": s} for s in request.sources] if request.sources else None
    return rag.index_documents(request.texts, metadatas)

@app.post("/api/index/default")
async def index_default():
    """Build index from the default knowledge base (Ritik's resume + projects)."""
    kb_path = os.path.join(config.DATA_DIR, "knowledge_base.txt")
    if not os.path.exists(kb_path):
        raise HTTPException(status_code=404, detail="knowledge_base.txt not found in /data")

    with open(kb_path, "r") as f:
        text = f.read()

    return rag.index_documents(
        texts=[text],
        metadatas=[{"source": "ritik_resume_projects.txt"}]
    )

@app.post("/api/index/file")
async def index_file(file: UploadFile = File(...)):
    """Build index from uploaded .txt file."""
    if not file.filename.endswith(".txt"):
        raise HTTPException(status_code=400, detail="Only .txt files supported")

    content = await file.read()
    text = content.decode("utf-8")
    return rag.index_documents(
        texts=[text],
        metadatas=[{"source": file.filename}]
    )

@app.get("/api/search")
async def raw_search(query: str, k: int = 5):
    """Raw vector search - returns chunks without LLM generation."""
    return rag.vector_store.search(query, k=k)

@app.get("/api/stats")
async def stats():
    """Full pipeline statistics."""
    return rag.get_stats()

@app.delete("/api/index")
async def delete_index():
    """Delete the current FAISS index from disk."""
    import shutil
    if os.path.exists(config.FAISS_INDEX_PATH):
        shutil.rmtree(config.FAISS_INDEX_PATH)
        rag.vector_store.index = None
        rag.vector_store.chunks = []
        rag.vector_store.chunk_count = 0
        return {"status": "Index deleted"}
    return {"status": "No index found"}
