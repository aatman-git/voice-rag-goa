"""
Unit tests for all 4 Chunking Strategies.
"""

import pytest
from src.chunking import get_chunker, SemanticChunker, HierarchicalChunker, MetadataAwareChunker, RecursiveCharacterChunker
from src.data.msmarco_xi_loader import MSMARCODoc


SAMPLE_DOC = MSMARCODoc(
    doc_id="test_doc_01",
    passage_id="p_test_01",
    language="hi",
    title="भारत का संविधान (Constitution of India)",
    text="भारत का संविधान 26 जनवरी 1950 को लागू हुआ था। यह दुनिया का सबसे लंबा लिखित संविधान है। डॉ. बी. आर. अम्बेडकर को संविधान का मुख्य वास्तुकार माना जाता है।",
    metadata={"topic": "Civics", "section": "Preamble"}
)


def test_recursive_chunking():
    chunker = RecursiveCharacterChunker(chunk_size=60, chunk_overlap=15)
    chunks = chunker.chunk_document(
        doc_id=SAMPLE_DOC.doc_id,
        text=SAMPLE_DOC.text,
        metadata=SAMPLE_DOC.metadata
    )
    assert len(chunks) >= 2
    for c in chunks:
        assert c.doc_id == SAMPLE_DOC.doc_id
        assert c.strategy == "recursive"
        assert len(c.text) > 0


def test_hierarchical_chunking():
    chunker = HierarchicalChunker(parent_chunk_size=100, child_chunk_size=40, child_overlap=10)
    chunks = chunker.chunk_document(
        doc_id=SAMPLE_DOC.doc_id,
        text=SAMPLE_DOC.text,
        metadata=SAMPLE_DOC.metadata
    )
    assert len(chunks) >= 2
    for c in chunks:
        assert c.parent_id is not None
        assert c.parent_text is not None
        assert c.metadata.get("is_child") is True


def test_metadata_aware_chunking():
    chunker = MetadataAwareChunker(chunk_size=100, include_headers=True)
    chunks = chunker.chunk_document(
        doc_id=SAMPLE_DOC.doc_id,
        text=SAMPLE_DOC.text,
        metadata={"title": SAMPLE_DOC.title, "language": SAMPLE_DOC.language}
    )
    assert len(chunks) >= 1
    assert "Title:" in chunks[0].text or "Lang:" in chunks[0].text


def test_semantic_chunking():
    chunker = SemanticChunker(max_chunk_sentences=2)
    chunks = chunker.chunk_document(
        doc_id=SAMPLE_DOC.doc_id,
        text=SAMPLE_DOC.text,
        metadata=SAMPLE_DOC.metadata
    )
    assert len(chunks) >= 1
    for c in chunks:
        assert c.strategy == "semantic"


def test_factory_selector():
    for strat in ["semantic", "hierarchical", "metadata_aware", "recursive"]:
        ch = get_chunker(strat)
        assert ch is not None
        assert ch.strategy_name == strat
