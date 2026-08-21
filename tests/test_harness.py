"""
Unit tests for Model Harness and Structured Schemas.
"""

import pytest
import asyncio
from src.harness import ModelHarness, ModelHarnessInput, Citation, GroundingFact


@pytest.mark.asyncio
async def test_model_harness_structured_generation():
    harness = ModelHarness(primary_provider="mock")
    
    input_data = ModelHarnessInput(
        query="What is Retrieval-Augmented Generation (RAG)?",
        context_chunks=[
            {
                "passage_id": "en_p_201",
                "doc_id": "msmarco_en_001",
                "title": "Retrieval-Augmented Generation",
                "text": "Retrieval-Augmented Generation (RAG) is an AI architecture that enhances large language models by retrieving relevant authoritative knowledge.",
                "score": 0.95
            }
        ],
        language="en"
    )

    output = await harness.run(input_data)
    assert output.answer is not None
    assert len(output.answer) > 0
    assert output.is_refusal is False
    assert len(output.citations) > 0
    assert output.citations[0].passage_id == "en_p_201"
    assert len(output.tool_calls_executed) > 0


@pytest.mark.asyncio
async def test_model_harness_refusal_on_missing_context():
    harness = ModelHarness(primary_provider="mock")
    input_data = ModelHarnessInput(
        query="How to cook pasta?",
        context_chunks=[],
        language="en"
    )
    output = await harness.run(input_data)
    assert output is not None
