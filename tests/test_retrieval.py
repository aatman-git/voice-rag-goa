"""
Unit tests for Vector DB and Hybrid Retrieval.
"""

import pytest
from src.chunking.recursive import RecursiveCharacterChunker
from src.retrieval import VectorStore, HybridSearchEngine, get_embedding_engine
from src.data.msmarco_xi_loader import MSMARCOXILoader


def test_vector_store_indexing_and_search():
    docs = MSMARCOXILoader.load_local()
    assert len(docs) > 0

    chunker = RecursiveCharacterChunker(chunk_size=150, chunk_overlap=30)
    chunks = chunker.chunk_batch(docs)

    vector_store = VectorStore()
    vector_store.clear()
    vector_store.add_chunks(chunks)

    assert len(vector_store.chunks) == len(chunks)

    # Search for Constitution in Hindi
    results = vector_store.search("संविधान", top_k=3)
    assert len(results) > 0
    assert results[0].score > 0.0


def test_hybrid_search():
    docs = MSMARCOXILoader.load_local()
    chunker = RecursiveCharacterChunker(chunk_size=150, chunk_overlap=30)
    chunks = chunker.chunk_batch(docs)

    vector_store = VectorStore()
    vector_store.clear()
    engine = HybridSearchEngine(vector_store=vector_store)
    engine.index_chunks(chunks)

    results = engine.search("RAG architecture retrieval", top_k=3)
    assert len(results) > 0
    assert "rag" in results[0].chunk.text.lower() or "retrieval" in results[0].chunk.text.lower()
