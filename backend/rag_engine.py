import time
import anthropic
from typing import Dict, List, Any
from backend.vector_store import VectorStore
from backend.config import config


# ── System Prompt ──────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are an AI assistant representing Ritik Kumar Maddi, 
a Software Engineer and MS Computer Science student at Florida Atlantic University.

Your job is to answer questions about Ritik's background, skills, work experience, 
projects, and career based ONLY on the context provided.

Rules:
- Answer only from the retrieved context. Do not fabricate details.
- Be specific and technical when describing projects and skills.
- If asked about something not in the context, say so clearly.
- Keep answers focused, professional, and concise.
- Use first person when describing Ritik's experience (e.g. "Ritik worked on...")"""


class RAGEngine:
    """
    Full RAG pipeline using:
    - sentence-transformers for embeddings (free, local)
    - FAISS for vector search
    - Anthropic Claude for generation
    """

    def __init__(self):
        self.vector_store = VectorStore()
        self.client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
        self.pipeline_stats = {
            "total_queries": 0,
            "total_time_ms": 0,
            "avg_time_ms": 0
        }

        # Try loading existing index
        loaded = self.vector_store.load()
        if loaded:
            print("✓ RAG Engine ready with existing index")
        else:
            print("⚠ No index found. POST /api/index/default to build one.")

    def index_documents(self, texts: List[str], metadatas: List[Dict] = None) -> Dict:
        """Build FAISS index from provided documents."""
        return self.vector_store.build_from_texts(texts, metadatas)

    def query(self, question: str) -> Dict[str, Any]:
        """
        Full 5-step RAG pipeline with per-step timing.
        Returns: answer + sources + step metrics
        """
        pipeline_start = time.time()
        steps = {}

        # ── Step 1: Query Processing ───────────────────────────────────────
        t = time.time()
        cleaned = question.strip()
        steps["query_processing"] = {
            "status": "complete",
            "time_ms": round((time.time() - t) * 1000, 1),
            "detail": f"{len(cleaned.split())} words"
        }

        # ── Step 2: Embedding Generation ──────────────────────────────────
        t = time.time()
        embed_result = self.vector_store.embeddings.embed_query_with_stats(cleaned)
        steps["embedding"] = {
            "status": "complete",
            "time_ms": embed_result["time_ms"],
            "detail": f"{embed_result['dimension']}-dim vector"
        }

        # ── Step 3: FAISS Vector Search ────────────────────────────────────
        t = time.time()
        search_result = self.vector_store.search(cleaned)
        chunks = search_result["chunks"]
        steps["vector_search"] = {
            "status": "complete",
            "time_ms": search_result["search_time_ms"],
            "detail": f"{len(chunks)} chunks retrieved"
        }

        if not chunks:
            return {
                "error": "No index built. POST /api/index/default first.",
                "steps": steps
            }

        # ── Step 4: Context Ranking ────────────────────────────────────────
        t = time.time()
        ranked = sorted(chunks, key=lambda x: x["similarity_score"], reverse=True)
        top_score = ranked[0]["similarity_score"] if ranked else 0
        steps["context_ranking"] = {
            "status": "complete",
            "time_ms": round((time.time() - t) * 1000, 1),
            "detail": f"Top score: {top_score}"
        }

        # ── Build context string ───────────────────────────────────────────
        context = "\n\n---\n\n".join([
            f"[Source: {c['source']} | Score: {c['similarity_score']}]\n{c['text']}"
            for c in ranked
        ])

        user_message = f"""Based on the following context about Ritik Kumar Maddi, answer this question:

CONTEXT:
{context}

QUESTION: {cleaned}

Answer based only on the context above:"""

        # ── Step 5: Claude Generation ──────────────────────────────────────
        t = time.time()
        response = self.client.messages.create(
            model=config.CLAUDE_MODEL,
            max_tokens=config.CLAUDE_MAX_TOKENS,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}]
        )
        answer = response.content[0].text
        gen_time = round((time.time() - t) * 1000, 1)

        steps["llm_generation"] = {
            "status": "complete",
            "time_ms": gen_time,
            "detail": f"{len(answer.split())} words generated"
        }

        # ── Total ──────────────────────────────────────────────────────────
        total_ms = round((time.time() - pipeline_start) * 1000, 1)
        self.pipeline_stats["total_queries"] += 1
        self.pipeline_stats["total_time_ms"] += total_ms
        self.pipeline_stats["avg_time_ms"] = round(
            self.pipeline_stats["total_time_ms"] /
            self.pipeline_stats["total_queries"], 1
        )

        # Format sources
        sources = [{
            "rank": c["rank"],
            "source": c["source"],
            "content_preview": c["text"][:200] + "..." if len(c["text"]) > 200 else c["text"],
            "similarity_score": c["similarity_score"],
            "faiss_index": c["faiss_index"]
        } for c in ranked]

        return {
            "question": cleaned,
            "answer": answer,
            "sources": sources,
            "steps": steps,
            "metrics": {
                "total_time_ms": total_ms,
                "chunks_retrieved": len(ranked),
                "llm_model": config.CLAUDE_MODEL,
                "embedding_model": config.EMBEDDING_MODEL,
                "top_similarity_score": top_score,
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens
            }
        }

    def get_stats(self) -> Dict:
        return {
            "pipeline_stats": self.pipeline_stats,
            "vector_store_stats": self.vector_store.get_stats(),
            "llm_model": config.CLAUDE_MODEL,
            "embedding_model": config.EMBEDDING_MODEL,
            "config": {
                "chunk_size": config.CHUNK_SIZE,
                "chunk_overlap": config.CHUNK_OVERLAP,
                "top_k": config.TOP_K
            }
        }
