"""
Semantic Chunking Strategy
Splits text into sentences (supporting Indic danda '।' and Latin punctuation),
evaluates sentence-to-sentence semantic divergence, and creates chunks at topic boundaries.
"""

import re
import numpy as np
from typing import List, Dict, Any, Optional
from .base import BaseChunker, Chunk


class SemanticChunker(BaseChunker):
    def __init__(
        self,
        similarity_threshold_percentile: float = 25.0,
        max_chunk_sentences: int = 4,
        min_chunk_chars: int = 40
    ):
        super().__init__(strategy_name="semantic")
        self.percentile = similarity_threshold_percentile
        self.max_sentences = max_chunk_sentences
        self.min_chars = min_chunk_chars
        self._embedder = None

    def _get_embedder(self):
        if self._embedder is None:
            # Lazy import to keep startup instantaneous
            from ..retrieval.embeddings import get_embedding_engine
            self._embedder = get_embedding_engine()
        return self._embedder

    def _split_into_sentences(self, text: str) -> List[str]:
        # Split on '.', '!', '?', or Indic danda '।' followed by whitespace
        pattern = r'(?<=[.!?।\n])\s+'
        sentences = [s.strip() for s in re.split(pattern, text) if s.strip()]
        if not sentences and text.strip():
            sentences = [text.strip()]
        return sentences

    def chunk_document(
        self,
        doc_id: str,
        text: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Chunk]:
        metadata = metadata or {}
        sentences = self._split_into_sentences(text)
        if len(sentences) <= 1:
            return [
                Chunk(
                    chunk_id=f"{doc_id}_sem_0",
                    doc_id=doc_id,
                    text=text.strip(),
                    strategy=self.strategy_name,
                    metadata=metadata
                )
            ]

        # Quick vector-based similarity between adjacent sentences
        embedder = self._get_embedder()
        embs = embedder.encode(sentences)  # shape: (N, D)
        
        # Normalize
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        norm_embs = embs / norms

        # Cosine similarity between sentence i and sentence i+1
        sims = np.sum(norm_embs[:-1] * norm_embs[1:], axis=1)

        # Breakpoints where similarity drops below percentile threshold
        threshold = np.percentile(sims, self.percentile) if len(sims) > 0 else 0.5
        breakpoints = [i for i, s in enumerate(sims) if s <= threshold]

        chunks: List[Chunk] = []
        current_group: List[str] = []
        current_chars = 0
        chunk_idx = 0

        for i, sent in enumerate(sentences):
            current_group.append(sent)
            current_chars += len(sent)

            # Trigger split if at breakpoint or exceeding max sentences
            is_break = (i in breakpoints) or (len(current_group) >= self.max_sentences)
            if is_break and current_chars >= self.min_chars:
                chunk_text = " ".join(current_group)
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc_id}_sem_{chunk_idx}",
                        doc_id=doc_id,
                        text=chunk_text,
                        strategy=self.strategy_name,
                        metadata={**metadata, "semantic_boundary": True, "sentence_count": len(current_group)}
                    )
                )
                chunk_idx += 1
                current_group = []
                current_chars = 0

        if current_group:
            chunk_text = " ".join(current_group)
            if chunks and len(chunk_text) < self.min_chars:
                # Merge with previous chunk if too short
                chunks[-1].text += " " + chunk_text
                chunks[-1].char_count = len(chunks[-1].text)
            else:
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc_id}_sem_{chunk_idx}",
                        doc_id=doc_id,
                        text=chunk_text,
                        strategy=self.strategy_name,
                        metadata={**metadata, "semantic_boundary": False, "sentence_count": len(current_group)}
                    )
                )

        return chunks
