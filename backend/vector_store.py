import os
import time
import pickle
from typing import List, Dict, Any, Optional
import faiss
import numpy as np
from langchain.text_splitter import RecursiveCharacterTextSplitter
from embeddings import LocalEmbeddings
from backend.config import config


class VectorStore:
    """
    FAISS vector store with:
    - Local sentence-transformer embeddings (no API cost)
    - Disk persistence
    - Similarity search with score conversion
    - Metadata storage alongside vectors
    """

    def __init__(self):
        self.embeddings = LocalEmbeddings()
        self.index: Optional[faiss.IndexFlatL2] = None
        self.chunks: List[Dict] = []   # Stores text + metadata per chunk
        self.chunk_count = 0
        self.doc_count = 0

    def build_from_texts(self, texts: List[str], metadatas: List[Dict] = None) -> Dict:
        """
        Split → embed → index pipeline.
        Saves index and chunk metadata to disk.
        """
        start = time.time()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ".", " ", ""]
        )

        self.chunks = []
        all_texts = []

        for i, text in enumerate(texts):
            meta = metadatas[i] if metadatas else {"source": f"document_{i}"}
            raw_chunks = splitter.split_text(text)
            for j, chunk in enumerate(raw_chunks):
                self.chunks.append({
                    "text": chunk,
                    "source": meta.get("source", f"doc_{i}"),
                    "chunk_id": j,
                    "doc_id": i
                })
                all_texts.append(chunk)

        # Generate embeddings
        print(f"Embedding {len(all_texts)} chunks...")
        embed_start = time.time()
        vectors = self.embeddings.embed_documents(all_texts)
        embed_time = round((time.time() - embed_start) * 1000, 1)
        print(f"✓ Embeddings done in {embed_time}ms")

        # Build FAISS index
        vectors_np = np.array(vectors, dtype=np.float32)
        self.index = faiss.IndexFlatL2(config.EMBEDDING_DIMENSION)
        self.index.add(vectors_np)

        self.chunk_count = len(self.chunks)
        self.doc_count = len(texts)

        # Save to disk
        self._save()

        elapsed = round((time.time() - start) * 1000, 1)

        return {
            "status": "success",
            "doc_count": self.doc_count,
            "chunk_count": self.chunk_count,
            "chunk_size": config.CHUNK_SIZE,
            "chunk_overlap": config.CHUNK_OVERLAP,
            "embedding_model": config.EMBEDDING_MODEL,
            "embedding_dimension": config.EMBEDDING_DIMENSION,
            "build_time_ms": elapsed,
            "embed_time_ms": embed_time
        }

    def _save(self):
        """Save FAISS index + chunk metadata to disk."""
        os.makedirs(config.FAISS_INDEX_PATH, exist_ok=True)
        faiss.write_index(
            self.index,
            os.path.join(config.FAISS_INDEX_PATH, "index.faiss")
        )
        with open(os.path.join(config.FAISS_INDEX_PATH, "chunks.pkl"), "wb") as f:
            pickle.dump(self.chunks, f)
        print(f"✓ Index saved to {config.FAISS_INDEX_PATH}")

    def load(self) -> bool:
        """Load FAISS index + chunk metadata from disk."""
        try:
            index_path = os.path.join(config.FAISS_INDEX_PATH, "index.faiss")
            chunks_path = os.path.join(config.FAISS_INDEX_PATH, "chunks.pkl")

            if not (os.path.exists(index_path) and os.path.exists(chunks_path)):
                return False

            self.index = faiss.read_index(index_path)
            with open(chunks_path, "rb") as f:
                self.chunks = pickle.load(f)

            self.chunk_count = len(self.chunks)
            print(f"✓ Loaded index with {self.chunk_count} chunks")
            return True
        except Exception as e:
            print(f"Failed to load index: {e}")
            return False

    def search(self, query: str, k: int = None) -> Dict:
        """
        Embed query → FAISS search → return top-k chunks with scores.
        """
        if not self.index or not self.chunks:
            return {"chunks": [], "search_time_ms": 0, "total_retrieved": 0}

        k = k or config.TOP_K
        start = time.time()

        # Embed query
        query_vector = self.embeddings.embed_query(query)
        query_np = np.array([query_vector], dtype=np.float32)

        # Search
        distances, indices = self.index.search(query_np, k)
        elapsed = round((time.time() - start) * 1000, 1)

        results = []
        for rank, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            if idx == -1:
                continue
            chunk = self.chunks[idx]
            # Convert L2 distance to similarity (0-1)
            similarity = round(float(1 / (1 + dist)), 4)
            results.append({
                "rank": rank + 1,
                "text": chunk["text"],
                "source": chunk["source"],
                "chunk_id": chunk["chunk_id"],
                "similarity_score": similarity,
                "l2_distance": round(float(dist), 4),
                "faiss_index": int(idx)
            })

        return {
            "chunks": results,
            "search_time_ms": elapsed,
            "total_retrieved": len(results)
        }

    def get_stats(self) -> Dict:
        return {
            "index_loaded": self.index is not None,
            "chunk_count": self.chunk_count,
            "doc_count": self.doc_count,
            "embedding_model": config.EMBEDDING_MODEL,
            "embedding_dimension": config.EMBEDDING_DIMENSION,
            "chunk_size": config.CHUNK_SIZE,
            "chunk_overlap": config.CHUNK_OVERLAP
        }
