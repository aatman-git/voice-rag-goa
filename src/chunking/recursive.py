"""
Recursive Character Chunking with Overlap Strategy
Hierarchically splits text across natural separators (\n\n, \n, Indic danda ।, punctuation, spaces)
with sliding window overlap.
"""

from typing import List, Dict, Any, Optional
from .base import BaseChunker, Chunk


class RecursiveCharacterChunker(BaseChunker):
    def __init__(
        self,
        chunk_size: int = 250,
        chunk_overlap: int = 50,
        separators: Optional[List[str]] = None
    ):
        super().__init__(strategy_name="recursive")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", "। ", "।", ". ", "! ", "? ", " ", ""]

    def _split_text(self, text: str, separators: List[str]) -> List[str]:
        final_chunks: List[str] = []
        separator = separators[-1]
        
        for sep in separators:
            if sep == "":
                separator = ""
                break
            if sep in text:
                separator = sep
                break

        splits = text.split(separator) if separator else list(text)

        current_doc: List[str] = []
        current_len = 0

        for s in splits:
            s_len = len(s) + len(separator)
            if current_len + s_len > self.chunk_size:
                if current_doc:
                    doc_text = separator.join(current_doc).strip()
                    if doc_text:
                        final_chunks.append(doc_text)
                    
                    # Compute overlap from end of current_doc
                    overlap_doc = []
                    overlap_len = 0
                    for prev_s in reversed(current_doc):
                        if overlap_len + len(prev_s) <= self.chunk_overlap:
                            overlap_doc.insert(0, prev_s)
                            overlap_len += len(prev_s)
                        else:
                            break
                    current_doc = overlap_doc
                    current_len = overlap_len

            current_doc.append(s)
            current_len += s_len

        if current_doc:
            doc_text = separator.join(current_doc).strip()
            if doc_text:
                final_chunks.append(doc_text)

        return final_chunks

    def chunk_document(
        self,
        doc_id: str,
        text: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Chunk]:
        metadata = metadata or {}
        raw_texts = self._split_text(text, self.separators)
        
        chunks: List[Chunk] = []
        for i, t in enumerate(raw_texts):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}_rec_{i}",
                    doc_id=doc_id,
                    text=t,
                    strategy=self.strategy_name,
                    metadata=metadata
                )
            )
        return chunks
