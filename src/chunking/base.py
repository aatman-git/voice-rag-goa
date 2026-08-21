"""
Base chunking interface and Chunk data models.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
import uuid


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    strategy: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    parent_id: Optional[str] = None
    parent_text: Optional[str] = None
    char_count: int = 0
    token_estimate: int = 0

    def __post_init__(self):
        self.char_count = len(self.text)
        self.token_estimate = max(1, len(self.text.split()))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "text": self.text,
            "strategy": self.strategy,
            "metadata": self.metadata,
            "parent_id": self.parent_id,
            "parent_text": self.parent_text,
            "char_count": self.char_count,
            "token_estimate": self.token_estimate
        }


class BaseChunker(ABC):
    """Abstract base class for all chunking strategies."""

    def __init__(self, strategy_name: str):
        self.strategy_name = strategy_name

    @abstractmethod
    def chunk_document(
        self,
        doc_id: str,
        text: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Chunk]:
        """Split a single document into chunks."""
        pass

    def chunk_batch(self, docs: List[Any]) -> List[Chunk]:
        """Chunk a batch of MSMARCODoc objects or dicts."""
        all_chunks: List[Chunk] = []
        for doc in docs:
            doc_id = getattr(doc, "doc_id", None) or doc.get("doc_id", str(uuid.uuid4()))
            text = getattr(doc, "text", None) or doc.get("text", "")
            meta = getattr(doc, "metadata", None) or doc.get("metadata", {})
            title = getattr(doc, "title", None) or doc.get("title", "")
            lang = getattr(doc, "language", None) or doc.get("language", "en")
            
            combined_meta = {**meta, "title": title, "language": lang}
            chunks = self.chunk_document(doc_id=doc_id, text=text, metadata=combined_meta)
            all_chunks.extend(chunks)
        return all_chunks
