"""
Pydantic Schemas for Structured Model Harness Inputs and Outputs.
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class Citation(BaseModel):
    passage_id: str = Field(description="Unique ID of the cited passage")
    doc_id: str = Field(description="Document ID")
    title: str = Field(description="Title of the source document")
    snippet: str = Field(description="Exact snippet or excerpt supporting the answer")
    relevance_score: float = Field(ge=0.0, le=1.0, description="Relevance score of this citation")


class GroundingFact(BaseModel):
    claim: str = Field(description="Specific factual claim made in the answer")
    is_verified: bool = Field(description="Whether the claim is supported by retrieved context")
    source_passage_id: Optional[str] = Field(None, description="Passage ID supporting the claim")


class ModelHarnessInput(BaseModel):
    query: str
    context_chunks: List[Dict[str, Any]]
    language: str = "en"
    allow_tool_calls: bool = True
    max_retries: int = 3
    temperature: float = 0.1


class ModelHarnessOutput(BaseModel):
    query: str
    answer: str = Field(description="Grounded, concise answer to the user question")
    language: str = Field(default="en", description="Language of the answer")
    confidence_score: float = Field(ge=0.0, le=1.0, default=1.0, description="Confidence score")
    citations: List[Citation] = Field(default_factory=list, description="Citations supporting the response")
    grounded_facts: List[GroundingFact] = Field(default_factory=list, description="Extracted factual claims")
    is_refusal: bool = Field(default=False, description="True if system refrained from answering due to missing facts")
    refusal_reason: Optional[str] = Field(default=None, description="Reason for refusal if applicable")
    tool_calls_executed: List[Dict[str, Any]] = Field(default_factory=list, description="Audit of tool calls made")
    retries_used: int = 0
    provider_used: str = "mock"
    latency_ms: float = 0.0
