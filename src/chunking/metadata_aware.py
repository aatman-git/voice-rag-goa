"""
Metadata-Aware Contextual Chunking Strategy
Prefixes and enriches each text chunk with document metadata (title, language,
topic, section tags) so vector representations preserve global document context.
"""

from typing import List, Dict, Any, Optional
from .base import BaseChunker, Chunk
from .recursive import RecursiveCharacterChunker


class MetadataAwareChunker(BaseChunker):
    def __init__(
        self,
        chunk_size: int = 250,
        chunk_overlap: int = 40,
        include_headers: bool = True
    ):
        super().__init__(strategy_name="metadata_aware")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.include_headers = include_headers
        self._inner_chunker = RecursiveCharacterChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    def _build_context_prefix(self, metadata: Dict[str, Any]) -> str:
        parts = []
        if "title" in metadata and metadata["title"]:
            parts.append(f"Title: {metadata['title']}")
        if "language" in metadata and metadata["language"]:
            parts.append(f"Lang: {metadata['language']}")
        if "topic" in metadata and metadata["topic"]:
            parts.append(f"Topic: {metadata['topic']}")
        if "section" in metadata and metadata["section"]:
            parts.append(f"Section: {metadata['section']}")
        
        if not parts:
            return ""
        return "[" + " | ".join(parts) + "]\n"

    def chunk_document(
        self,
        doc_id: str,
        text: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Chunk]:
        metadata = metadata or {}
        prefix = self._build_context_prefix(metadata)
        
        # Split raw text using recursive splitter
        raw_chunks = self._inner_chunker.chunk_document(doc_id=doc_id, text=text, metadata=metadata)
        
        enriched_chunks: List[Chunk] = []
        for i, rc in enumerate(raw_chunks):
            enriched_text = f"{prefix}{rc.text}" if self.include_headers else rc.text
            enriched_chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}_meta_{i}",
                    doc_id=doc_id,
                    text=enriched_text,
                    strategy=self.strategy_name,
                    metadata={
                        **metadata,
                        "has_metadata_prefix": bool(prefix),
                        "raw_chunk_length": len(rc.text)
                    }
                )
            )
        return enriched_chunks
