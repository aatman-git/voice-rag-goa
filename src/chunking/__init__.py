"""
Chunking package exposing multi-strategy chunkers and a factory selector.
"""

from typing import Dict, Type
from .base import BaseChunker, Chunk
from .semantic import SemanticChunker
from .hierarchical import HierarchicalChunker
from .metadata_aware import MetadataAwareChunker
from .recursive import RecursiveCharacterChunker

CHUNKER_REGISTRY: Dict[str, Type[BaseChunker]] = {
    "semantic": SemanticChunker,
    "hierarchical": HierarchicalChunker,
    "metadata_aware": MetadataAwareChunker,
    "recursive": RecursiveCharacterChunker
}

def get_chunker(strategy: str = "hierarchical", **kwargs) -> BaseChunker:
    """Factory method to get a chunker by strategy name."""
    strategy_clean = strategy.lower().strip()
    if strategy_clean not in CHUNKER_REGISTRY:
        raise ValueError(
            f"Unknown chunking strategy '{strategy}'. "
            f"Available strategies: {list(CHUNKER_REGISTRY.keys())}"
        )
    return CHUNKER_REGISTRY[strategy_clean](**kwargs)

__all__ = [
    "BaseChunker",
    "Chunk",
    "SemanticChunker",
    "HierarchicalChunker",
    "MetadataAwareChunker",
    "RecursiveCharacterChunker",
    "get_chunker",
    "CHUNKER_REGISTRY"
]
