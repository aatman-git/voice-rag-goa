"""
Hierarchical (Parent-Document) Chunking Strategy
Generates fine-grained child chunks (for vector lookup precision) mapped to
broader parent chunks (for LLM context grounding).
"""

from typing import List, Dict, Any, Optional
from .base import BaseChunker, Chunk


class HierarchicalChunker(BaseChunker):
    def __init__(
        self,
        parent_chunk_size: int = 400,
        parent_overlap: int = 50,
        child_chunk_size: int = 120,
        child_overlap: int = 30
    ):
        super().__init__(strategy_name="hierarchical")
        self.parent_size = parent_chunk_size
        self.parent_overlap = parent_overlap
        self.child_size = child_chunk_size
        self.child_overlap = child_overlap

    def _split_text_with_overlap(self, text: str, size: int, overlap: int) -> List[str]:
        if len(text) <= size:
            return [text]
        step = max(1, size - overlap)
        chunks = []
        for i in range(0, len(text), step):
            segment = text[i:i + size].strip()
            if segment:
                chunks.append(segment)
            if i + size >= len(text):
                break
        return chunks

    def chunk_document(
        self,
        doc_id: str,
        text: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Chunk]:
        metadata = metadata or {}
        parent_texts = self._split_text_with_overlap(text, self.parent_size, self.parent_overlap)
        all_chunks: List[Chunk] = []

        for p_idx, p_text in enumerate(parent_texts):
            p_id = f"{doc_id}_parent_{p_idx}"
            
            # Split parent text into granular child chunks
            child_texts = self._split_text_with_overlap(p_text, self.child_size, self.child_overlap)
            
            for c_idx, c_text in enumerate(child_texts):
                c_id = f"{doc_id}_child_{p_idx}_{c_idx}"
                all_chunks.append(
                    Chunk(
                        chunk_id=c_id,
                        doc_id=doc_id,
                        text=c_text,
                        strategy=self.strategy_name,
                        metadata={
                            **metadata,
                            "parent_id": p_id,
                            "is_child": True,
                            "parent_index": p_idx,
                            "child_index": c_idx
                        },
                        parent_id=p_id,
                        parent_text=p_text
                    )
                )

        return all_chunks
