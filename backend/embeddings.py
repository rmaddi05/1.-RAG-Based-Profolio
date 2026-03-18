import time
import numpy as np
from typing import List
from sentence_transformers import SentenceTransformer
from langchain.embeddings.base import Embeddings
from backend.config import config


class LocalEmbeddings(Embeddings):
    """
    Local embeddings using sentence-transformers.
    Model: all-MiniLM-L6-v2 (384-dim, fast, free)
    No API calls - runs entirely on CPU.
    """

    def __init__(self):
        print(f"Loading embedding model: {config.EMBEDDING_MODEL}")
        self.model = SentenceTransformer(config.EMBEDDING_MODEL)
        self.dimension = config.EMBEDDING_DIMENSION
        self.model_name = config.EMBEDDING_MODEL
        print(f"✓ Embedding model loaded ({self.dimension}-dim)")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of document chunks."""
        embeddings = self.model.encode(texts, show_progress_bar=False)
        return embeddings.tolist()

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query string."""
        embedding = self.model.encode([text], show_progress_bar=False)
        return embedding[0].tolist()

    def embed_query_with_stats(self, text: str) -> dict:
        """Embed query and return stats for pipeline tracking."""
        start = time.time()
        vector = self.embed_query(text)
        elapsed = round((time.time() - start) * 1000, 1)
        return {
            "vector": vector,
            "dimension": len(vector),
            "time_ms": elapsed,
            "model": self.model_name
        }
