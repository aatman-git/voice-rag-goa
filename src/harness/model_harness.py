"""
Structured Model Harness: Orchestration, Retries, Tool Execution, Schema Validation.
"""

import time
import json
import asyncio
import logging
from typing import Dict, Any, List, Optional
from .schemas import ModelHarnessInput, ModelHarnessOutput, Citation, GroundingFact
from .llm_clients import FastLLMClient, GroqLLMClient, GeminiFlashLLMClient, MockFastLLMClient
from ..config import settings

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """You are a precise, low-latency, voice-enabled Retrieval-Augmented Generation assistant.
You answer user queries strictly using the provided MSMARCO-XI context passages.
Rules:
1. Answer concisely and factually based ONLY on the retrieved passages.
2. If the context does not contain the answer, set is_refusal to true, refusal_reason to "Missing factual support in retrieved context", and politely decline.
3. Every factual claim must be cited with the exact passage_id and snippet.
4. Output MUST adhere to this exact JSON schema:
{
  "answer": "Grounded answer text in user's language",
  "confidence_score": 0.0 to 1.0,
  "citations": [
    {
      "passage_id": "hi_p_101",
      "doc_id": "msmarco_hi_001",
      "title": "Document Title",
      "snippet": "Direct excerpt",
      "relevance_score": 0.95
    }
  ],
  "grounded_facts": [
    {
      "claim": "Specific fact statement",
      "is_verified": true,
      "source_passage_id": "hi_p_101"
    }
  ],
  "is_refusal": false,
  "refusal_reason": null
}
"""


class ModelHarness:
    """Structured orchestration harness around the LLM."""

    def __init__(self, primary_provider: Optional[str] = None):
        self.primary_provider_name = primary_provider or settings.llm_provider
        self.providers: Dict[str, FastLLMClient] = {
            "groq": GroqLLMClient(),
            "gemini": GeminiFlashLLMClient(),
            "mock": MockFastLLMClient()
        }

    def _build_context_prompt(self, query: str, chunks: List[Dict[str, Any]]) -> str:
        prompt_parts = [f"USER QUERY: {query}\n", "RETRIEVED CONTEXT PASSAGES:"]
        for i, c in enumerate(chunks):
            pid = c.get("passage_id") or c.get("chunk_id", f"p_{i}")
            doc_id = c.get("doc_id", f"doc_{i}")
            title = c.get("title") or c.get("metadata", {}).get("title", "")
            text = c.get("parent_text") or c.get("text", "")
            score = c.get("score", 0.0)
            prompt_parts.append(
                f"[Passage {i+1} | ID: {pid} | Doc: {doc_id} | Title: {title} | Similarity: {score:.3f}]\n{text}\n"
            )

        prompt_parts.append(
            "\nProduce the structured JSON response according to the system instructions."
        )
        return "\n".join(prompt_parts)

    def _execute_harness_tools(self, query: str, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Executes harness-level verification tools before final synthesis."""
        tool_audits = []
        
        # Tool 1: Passage Relevance Evaluator
        high_rel_count = sum(1 for c in chunks if c.get("score", 0.0) > 0.4)
        tool_audits.append({
            "tool_name": "evaluate_passage_relevance",
            "status": "success",
            "result": {"high_relevance_passages": high_rel_count, "total_candidates": len(chunks)}
        })

        # Tool 2: Language Alignment Tool
        query_lang_indic = any(ord(char) >= 0x0900 and ord(char) <= 0x0D7F for char in query)
        tool_audits.append({
            "tool_name": "detect_query_script",
            "status": "success",
            "result": {"is_indic_script": query_lang_indic}
        })

        return tool_audits

    async def run(self, input_data: ModelHarnessInput) -> ModelHarnessOutput:
        start_time = time.perf_counter()
        query = input_data.query
        chunks = input_data.context_chunks
        max_retries = input_data.max_retries

        # Execute harness tools
        tool_results = []
        if input_data.allow_tool_calls:
            tool_results = self._execute_harness_tools(query, chunks)

        prompt = self._build_context_prompt(query, chunks)

        # Provider fallback order
        provider_order = [self.primary_provider_name]
        for fallback in ["groq", "gemini", "mock"]:
            if fallback not in provider_order:
                provider_order.append(fallback)

        retries_count = 0
        last_error = None
        raw_json = None
        used_provider = "mock"

        for provider_name in provider_order:
            client = self.providers.get(provider_name, self.providers["mock"])
            for attempt in range(max_retries):
                try:
                    logger.debug(f"Calling LLM provider '{provider_name}' (attempt {attempt+1})...")
                    raw_json = await client.generate_structured(
                        prompt=prompt,
                        system_prompt=SYSTEM_PROMPT,
                        temperature=input_data.temperature
                    )
                    used_provider = provider_name
                    break
                except Exception as e:
                    retries_count += 1
                    last_error = e
                    logger.warning(f"Provider '{provider_name}' attempt {attempt+1} failed: {e}")
                    await asyncio.sleep(0.02 * (2 ** attempt))  # Fast jittered backoff

            if raw_json is not None:
                break

        # Fallback to mock if all remote providers failed
        if raw_json is None:
            logger.warning("All primary providers failed. Invoking MockFastLLMClient fallback.")
            raw_json = await self.providers["mock"].generate_structured(prompt, SYSTEM_PROMPT)
            used_provider = "mock_fallback"

        # Validate with Pydantic schema
        try:
            citations = [Citation(**c) for c in raw_json.get("citations", [])]
            facts = [GroundingFact(**f) for f in raw_json.get("grounded_facts", [])]
            
            output = ModelHarnessOutput(
                query=query,
                answer=raw_json.get("answer", "No answer generated"),
                language=input_data.language,
                confidence_score=float(raw_json.get("confidence_score", 0.9)),
                citations=citations,
                grounded_facts=facts,
                is_refusal=bool(raw_json.get("is_refusal", False)),
                refusal_reason=raw_json.get("refusal_reason"),
                tool_calls_executed=tool_results,
                retries_used=retries_count,
                provider_used=used_provider,
                latency_ms=(time.perf_counter() - start_time) * 1000
            )
            return output
        except Exception as e:
            logger.error(f"Pydantic schema validation error: {e}. Recovering...")
            return ModelHarnessOutput(
                query=query,
                answer=str(raw_json.get("answer", "Information retrieved.")),
                language=input_data.language,
                confidence_score=0.7,
                citations=[],
                grounded_facts=[],
                is_refusal=False,
                tool_calls_executed=tool_results,
                retries_used=retries_count,
                provider_used=used_provider,
                latency_ms=(time.perf_counter() - start_time) * 1000
            )
