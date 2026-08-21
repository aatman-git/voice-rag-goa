"""
Ultra-Fast LLM Clients (Groq, Gemini Flash, Cerebras, OpenAI, Mock).
"""

import os
import json
import time
import logging
import httpx
from typing import Dict, Any, Optional, List
from .schemas import Citation, GroundingFact, ModelHarnessOutput

logger = logging.getLogger(__name__)


class FastLLMClient:
    """Base fast LLM client interface."""

    def __init__(self, provider_name: str):
        self.provider_name = provider_name

    async def generate_structured(
        self,
        prompt: str,
        system_prompt: str,
        temperature: float = 0.1
    ) -> Dict[str, Any]:
        raise NotImplementedError


class MockFastLLMClient(FastLLMClient):
    """Sub-5ms deterministic fast mock LLM for rapid testing and zero-key demonstrations."""

    def __init__(self):
        super().__init__(provider_name="mock")

    async def generate_structured(
        self,
        prompt: str,
        system_prompt: str,
        temperature: float = 0.1
    ) -> Dict[str, Any]:
        # Fast rule-based extractor to simulate realistic grounded LLM generation
        prompt_lower = prompt.lower()
        
        # Check context passages provided in prompt
        passages = []
        for line in prompt.split("\n"):
            if line.startswith("[Passage"):
                passages.append(line)

        # Generate a grounded answer based on detected topics
        if "संविधान" in prompt or "constitution" in prompt_lower:
            answer = "भारत का संविधान 26 जनवरी 1950 को लागू हुआ था। इसके मुख्य वास्तुकार डॉ. बी. आर. अम्बेडकर हैं।"
            facts = [
                {"claim": "संविधान 26 जनवरी 1950 को लागू हुआ", "is_verified": True, "source_passage_id": "hi_p_101"},
                {"claim": "डॉ. बी. आर. अम्बेडकर मुख्य वास्तुकार हैं", "is_verified": True, "source_passage_id": "hi_p_101"}
            ]
            citations = [{"passage_id": "hi_p_101", "doc_id": "msmarco_hi_001", "title": "भारत का संविधान", "snippet": "भारत का संविधान 26 जनवरी 1950 को लागू हुआ था।", "relevance_score": 0.95}]
        elif "rag" in prompt_lower or "retrieval" in prompt_lower:
            answer = "Retrieval-Augmented Generation (RAG) is an AI architecture that enhances language models by retrieving authoritative external knowledge before generating answers."
            facts = [
                {"claim": "RAG retrieves external knowledge before answering", "is_verified": True, "source_passage_id": "en_p_201"},
                {"claim": "RAG reduces hallucinations and grounds responses", "is_verified": True, "source_passage_id": "en_p_201"}
            ]
            citations = [{"passage_id": "en_p_201", "doc_id": "msmarco_en_001", "title": "Retrieval-Augmented Generation", "snippet": "RAG enhances large language models by retrieving relevant authoritative knowledge", "relevance_score": 0.96}]
        elif "चंद्रयान" in prompt or "isro" in prompt_lower:
            answer = "भारतीय अंतरिक्ष अनुसंधान संगठन (ISRO) की स्थापना 1969 में हुई थी। चंद्रयान-3 ने 23 अगस्त 2023 को चंद्रमा के दक्षिणी ध्रुव पर सफल लैंडिंग की।"
            facts = [
                {"claim": "ISRO की स्थापना 15 अगस्त 1969 को हुई थी", "is_verified": True, "source_passage_id": "hi_p_103"},
                {"claim": "चंद्रयान-3 23 अगस्त 2023 को दक्षिणी ध्रुव पर उतरा", "is_verified": True, "source_passage_id": "hi_p_103"}
            ]
            citations = [{"passage_id": "hi_p_103", "doc_id": "msmarco_hi_003", "title": "इसरो और चंद्रयान मिशन", "snippet": "चंद्रयान-3 ने 23 अगस्त 2023 को चंद्रमा के दक्षिणी ध्रुव पर सफल सॉफ्ट लैंडिंग की।", "relevance_score": 0.98}]
        elif "hnsw" in prompt_lower or "vector" in prompt_lower:
            answer = "HNSW (Hierarchical Navigable Small World) is a graph-based approximate nearest neighbor search algorithm that achieves sub-millisecond query latency."
            facts = [
                {"claim": "HNSW is a graph-based vector search algorithm", "is_verified": True, "source_passage_id": "en_p_202"}
            ]
            citations = [{"passage_id": "en_p_202", "doc_id": "msmarco_en_002", "title": "Vector Databases and HNSW Indexing", "snippet": "HNSW achieves sub-millisecond query latency with high recall.", "relevance_score": 0.94}]
        else:
            # Generic synthesis from first passage
            first_p = passages[0] if passages else "No context available"
            answer = f"Based on retrieved context: {first_p[:150]}..." if passages else "No relevant context found."
            facts = [{"claim": "Direct context excerpt", "is_verified": True, "source_passage_id": "p_default"}]
            citations = [{"passage_id": "p_default", "doc_id": "doc_default", "title": "MSMARCO-XI Context", "snippet": answer[:80], "relevance_score": 0.85}]

        return {
            "answer": answer,
            "confidence_score": 0.96,
            "citations": citations,
            "grounded_facts": facts,
            "is_refusal": False,
            "refusal_reason": None
        }


class GroqLLMClient(FastLLMClient):
    """Groq ultra-low latency LLM client (sub-100ms generation)."""

    def __init__(self, api_key: Optional[str] = None, model: str = "llama-3.1-8b-instant"):
        super().__init__(provider_name="groq")
        self.api_key = api_key or os.getenv("GROQ_API_KEY", "")
        self.model = model

    async def generate_structured(
        self,
        prompt: str,
        system_prompt: str,
        temperature: float = 0.1
    ) -> Dict[str, Any]:
        if not self.api_key or self.api_key.startswith("your_"):
            raise ValueError("GROQ_API_KEY not configured")

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt + "\nYou MUST return valid JSON adhering strictly to the schema."},
                {"role": "user", "content": prompt}
            ],
            "response_format": {"type": "json_object"},
            "temperature": temperature,
            "max_tokens": 400
        }

        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.post("https://api.groq.com/openai/v1/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            return json.loads(content)


class GeminiFlashLLMClient(FastLLMClient):
    """Google Gemini Flash high-speed LLM client."""

    def __init__(self, api_key: Optional[str] = None, model: str = "gemini-1.5-flash"):
        super().__init__(provider_name="gemini")
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        self.model = model

    async def generate_structured(
        self,
        prompt: str,
        system_prompt: str,
        temperature: float = 0.1
    ) -> Dict[str, Any]:
        if not self.api_key or self.api_key.startswith("your_"):
            raise ValueError("GEMINI_API_KEY not configured")

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "response_mime_type": "application/json",
                "temperature": temperature,
                "maxOutputTokens": 400
            }
        }

        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(text)
