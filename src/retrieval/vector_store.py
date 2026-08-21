"""
In-Memory Vector Database with Sub-Millisecond Cosine Search
Supports parent document retrieval resolution and metadata filtering.
"""

import time
import logging
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from ..chunking.base import Chunk
from .embeddings import get_embedding_engine, EmbeddingEngine

logger = logging.getLogger(__name__)

class SearchResult:
    def __init__(
        self,
        chunk: Chunk,
        score: float,
        parent_text: Optional[str] = None
    ):
        self.chunk = chunk
        self.score = score
        self.parent_text = parent_text or chunk.parent_text or chunk.text

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "text": self.chunk.text,
            "parent_text": self.parent_text,
            "strategy": self.chunk.strategy,
            "score": round(float(self.score), 4),
            "metadata": self.chunk.metadata
        }


class VectorStore:
    """High-speed in-memory vector database."""

    def __init__(self, embedder: Optional[EmbeddingEngine] = None):
        self.embedder = embedder or get_embedding_engine()
        self.chunks: List[Chunk] = []
        self.vectors: Optional[np.ndarray] = None
        self._doc_map: Dict[str, Chunk] = {}

    def clear(self):
        self.chunks = []
        self.vectors = None
        self._doc_map = {}

    def add_chunks(self, chunks: List[Chunk]):
        if not chunks:
            return

        texts = [c.text for c in chunks]
        start = time.perf_counter()
        embs = self.embedder.encode(texts)
        duration_ms = (time.perf_counter() - start) * 1000

        if self.vectors is None:
            self.vectors = embs
        else:
            self.vectors = np.vstack([self.vectors, embs])

        for c in chunks:
            self.chunks.append(c)
            self._doc_map[c.chunk_id] = c

        logger.info(f"Indexed {len(chunks)} chunks into VectorStore in {duration_ms:.2f}ms. Total: {len(self.chunks)}")

    def search(
        self,
        query: str,
        top_k: int = 4,
        min_score: float = 0.0,
        filter_language: Optional[str] = None
    ) -> List[SearchResult]:
        if not self.chunks or self.vectors is None:
            return []

        # Encode query
        q_emb = self.embedder.encode(query)  # (D,)
        q_norm = np.linalg.norm(q_emb)
        if q_norm > 0:
            q_emb = q_emb / q_norm

        # Compute cosine similarity using vectorized dot product
        # vectors are already normalized (N, D)
        scores = np.dot(self.vectors, q_emb)  # (N,)

        # Apply filtering if requested
        valid_indices = []
        for i, chunk in enumerate(self.chunks):
            if filter_language and chunk.metadata.get("language") != filter_language:
                continue
            if scores[i] >= min_score:
                valid_indices.append(i)

        if not valid_indices:
            # Fallback to top matches without hard min_score if strictly needed
            top_indices = np.argsort(scores)[::-1][:top_k]
        else:
            filtered_scores = scores[valid_indices]
            sorted_relative = np.argsort(filtered_scores)[::-1][:top_k]
            top_indices = [valid_indices[idx] for idx in sorted_relative]

        results: List[SearchResult] = []
        seen_parents = set()

        for idx in top_indices:
            chunk = self.chunks[idx]
            parent_id = chunk.parent_id
            
            # Avoid redundant parent duplication in hierarchical mode
            if parent_id and parent_id in seen_parents:
                continue
            if parent_id:
                seen_parents.add(parent_id)

            results.append(SearchResult(
                chunk=chunk,
                score=float(scores[idx]),
                parent_text=chunk.parent_text
            ))

        return results
