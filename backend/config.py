import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # ── Anthropic Settings ─────────────────────────────────
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "Paste Your Key Here")
    CLAUDE_MODEL: str = os.getenv("CLAUDE_MODEL", "claude-3-5-sonnet-20241022")
    CLAUDE_MAX_TOKENS: int = int(os.getenv("CLAUDE_MAX_TOKENS", "1024"))
    CLAUDE_TEMPERATURE: float = float(os.getenv("CLAUDE_TEMPERATURE", "0.0"))

    # ── Embedding Settings ─────────────────────────────────
    # Using sentence-transformers (free, local - no API cost)
    EMBEDDING_MODEL: str = os.getenv(
        "EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2"
    )
    EMBEDDING_DIMENSION: int = 384  # MiniLM-L6 dimension

    # ── RAG Settings ───────────────────────────────────────
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "512"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "64"))
    TOP_K: int = int(os.getenv("TOP_K", "5"))
    FETCH_K: int = int(os.getenv("FETCH_K", "20"))

    # ── Paths ──────────────────────────────────────────────
    DATA_DIR: str = os.getenv("DATA_DIR", "../data")
    FAISS_INDEX_PATH: str = os.getenv("FAISS_INDEX_PATH", "../data/faiss_index")

    # ── Server ─────────────────────────────────────────────
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))
    CORS_ORIGINS: list = ["*"]

config = Config()
