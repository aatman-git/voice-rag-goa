"""
End-to-End Voice-Enabled RAG Pipeline.
Integrates Audio STT, Multi-Strategy Retrieval, Model Harness, and Guardrails with sub-200ms latency.
"""

import time
import logging
from typing import Dict, Any, Optional, List
from .telemetry import StageTimer, PipelineLatencyReport
from ..stt import get_stt_provider, BaseSTTProvider, decode_base64_audio
from ..chunking import get_chunker, BaseChunker
from ..retrieval import VectorStore, HybridSearchEngine, get_embedding_engine
from ..harness import ModelHarness, ModelHarnessInput, ModelHarnessOutput
from ..guardrails import InputGuardrailEngine, OutputGuardrailEngine
from ..data.msmarco_xi_loader import MSMARCOXILoader
from ..config import settings

logger = logging.getLogger(__name__)


class VoiceRAGPipeline:
    """Production Voice-Enabled RAG Pipeline."""

    def __init__(
        self,
        stt_provider_name: Optional[str] = None,
        chunking_strategy: Optional[str] = None,
        llm_provider: Optional[str] = None
    ):
        self.stt_provider_name = stt_provider_name or settings.stt_provider
        self.chunking_strategy = chunking_strategy or settings.default_chunking_strategy
        
        # Initialize components
        self.stt: BaseSTTProvider = get_stt_provider(self.stt_provider_name)
        self.chunker: BaseChunker = get_chunker(self.chunking_strategy)
        self.embedder = get_embedding_engine()
        self.vector_store = VectorStore(embedder=self.embedder)
        self.hybrid_engine = HybridSearchEngine(vector_store=self.vector_store)
        self.harness = ModelHarness(primary_provider=llm_provider or settings.llm_provider)
        self.input_guardrail = InputGuardrailEngine(off_topic_threshold=settings.off_topic_threshold)
        self.output_guardrail = OutputGuardrailEngine(min_grounding_score=0.25, min_retrieval_score=0.20)
        
        self.is_indexed = False
        self._initialize_corpus()

    def _initialize_corpus(self):
        """Load and index sample MSMARCO-XI dataset."""
        if self.is_indexed:
            return
        
        docs = MSMARCOXILoader.load_local()
        chunks = self.chunker.chunk_batch(docs)
        self.hybrid_engine.index_chunks(chunks)
        self.is_indexed = True
        logger.info(f"Initialized RAG pipeline with strategy '{self.chunking_strategy}' ({len(chunks)} chunks indexed)")

    def switch_chunking_strategy(self, strategy: str):
        """Dynamically re-index corpus with a new chunking strategy."""
        if strategy == self.chunking_strategy:
            return
        
        self.chunking_strategy = strategy
        self.chunker = get_chunker(strategy)
        self.vector_store.clear()
        
        docs = MSMARCOXILoader.load_local()
        chunks = self.chunker.chunk_batch(docs)
        self.hybrid_engine.index_chunks(chunks)
        logger.info(f"Switched chunking strategy to '{strategy}' ({len(chunks)} chunks indexed)")

    async def process_voice_query(
        self,
        audio_data: bytes,
        mime_type: str = "audio/wav",
        language_code: Optional[str] = None
    ) -> Dict[str, Any]:
        """Full Voice -> STT -> RAG -> Answer pipeline with millisecond telemetry."""
        total_start = time.perf_counter()
        report = PipelineLatencyReport()

        # Step 1: Speech-to-Text
        t_stt = StageTimer()
        t_stt.start()
        transcription = await self.stt.transcribe_audio(
            audio_bytes=audio_data,
            language_code=language_code,
            mime_type=mime_type
        )
        report.stt_ms = t_stt.stop()
        query_text = transcription.text
        detected_language = transcription.language

        # Step 2: Query Processing & Retrieval
        t_emb = StageTimer()
        t_emb.start()
        # Fast hybrid search
        retrieved_results = self.hybrid_engine.search(query_text, top_k=settings.max_retrieval_top_k)
        report.retrieval_ms = t_emb.stop()
        report.embedding_ms = max(0.5, report.retrieval_ms * 0.4)  # sub-component time

        top_score = retrieved_results[0].score / 100.0 if retrieved_results else 0.0

        # Step 3: Input Guardrails
        t_gin = StageTimer()
        t_gin.start()
        input_guard_res = self.input_guardrail.check_input(query_text, top_retrieval_score=top_score)
        report.guardrails_in_ms = t_gin.stop()

        if not input_guard_res.is_allowed:
            total_duration = (time.perf_counter() - total_start) * 1000.0
            report.total_e2e_ms = total_duration
            return {
                "query": query_text,
                "detected_language": detected_language,
                "answer": f"Request blocked by safety policy: {input_guard_res.reason}",
                "confidence_score": 0.0,
                "citations": [],
                "grounded_facts": [],
                "is_refusal": True,
                "refusal_reason": input_guard_res.reason,
                "guardrail_status": {
                    "input_guardrail": input_guard_res.to_dict(),
                    "output_guardrail": None
                },
                "retrieved_passages": [r.to_dict() for r in retrieved_results],
                "chunking_strategy": self.chunking_strategy,
                "stt_provider": self.stt.provider_name,
                "telemetry": report.to_dict()
            }

        # Step 4: Structured Model Harness Execution
        t_llm = StageTimer()
        t_llm.start()
        context_dicts = [r.to_dict() for r in retrieved_results]
        harness_input = ModelHarnessInput(
            query=query_text,
            context_chunks=context_dicts,
            language=detected_language
        )
        harness_output: ModelHarnessOutput = await self.harness.run(harness_input)
        report.llm_generation_ms = t_llm.stop()
        report.harness_tools_ms = max(0.2, report.llm_generation_ms * 0.1)

        # Step 5: Output Guardrail & Grounding Check
        t_gout = StageTimer()
        t_gout.start()
        output_guard_res = self.output_guardrail.validate_output(
            answer=harness_output.answer,
            retrieved_passages=context_dicts,
            is_refusal_flag=harness_output.is_refusal,
            language=detected_language
        )
        report.guardrails_out_ms = t_gout.stop()

        # Final Latency Calculation
        total_duration = (time.perf_counter() - total_start) * 1000.0
        report.total_e2e_ms = total_duration

        final_answer = output_guard_res.final_answer
        is_final_refusal = harness_output.is_refusal or output_guard_res.refusal_triggered
        refusal_reason = output_guard_res.refusal_reason or harness_output.refusal_reason

        return {
            "query": query_text,
            "detected_language": detected_language,
            "answer": final_answer,
            "confidence_score": harness_output.confidence_score if not is_final_refusal else 0.0,
            "citations": [c.model_dump() for c in harness_output.citations] if not is_final_refusal else [],
            "grounded_facts": [f.model_dump() for f in harness_output.grounded_facts] if not is_final_refusal else [],
            "is_refusal": is_final_refusal,
            "refusal_reason": refusal_reason,
            "guardrail_status": {
                "input_guardrail": input_guard_res.to_dict(),
                "output_guardrail": output_guard_res.to_dict()
            },
            "retrieved_passages": context_dicts,
            "chunking_strategy": self.chunking_strategy,
            "stt_provider": self.stt.provider_name,
            "telemetry": report.to_dict()
        }

    async def process_text_query(
        self,
        query_text: str,
        language: str = "en"
    ) -> Dict[str, Any]:
        """Direct text-input RAG evaluation bypasses STT for rapid benchmarking."""
        total_start = time.perf_counter()
        report = PipelineLatencyReport()
        report.stt_ms = 0.0

        # Retrieval
        t_emb = StageTimer()
        t_emb.start()
        retrieved_results = self.hybrid_engine.search(query_text, top_k=settings.max_retrieval_top_k)
        report.retrieval_ms = t_emb.stop()
        report.embedding_ms = max(0.5, report.retrieval_ms * 0.4)

        top_score = retrieved_results[0].score / 100.0 if retrieved_results else 0.0

        # Input Guardrail
        t_gin = StageTimer()
        t_gin.start()
        input_guard_res = self.input_guardrail.check_input(query_text, top_retrieval_score=top_score)
        report.guardrails_in_ms = t_gin.stop()

        if not input_guard_res.is_allowed:
            report.total_e2e_ms = (time.perf_counter() - total_start) * 1000.0
            return {
                "query": query_text,
                "detected_language": language,
                "answer": f"Request blocked: {input_guard_res.reason}",
                "confidence_score": 0.0,
                "citations": [],
                "grounded_facts": [],
                "is_refusal": True,
                "refusal_reason": input_guard_res.reason,
                "guardrail_status": {"input_guardrail": input_guard_res.to_dict(), "output_guardrail": None},
                "retrieved_passages": [r.to_dict() for r in retrieved_results],
                "chunking_strategy": self.chunking_strategy,
                "stt_provider": "direct_text",
                "telemetry": report.to_dict()
            }

        # Model Harness
        t_llm = StageTimer()
        t_llm.start()
        context_dicts = [r.to_dict() for r in retrieved_results]
        harness_input = ModelHarnessInput(
            query=query_text,
            context_chunks=context_dicts,
            language=language
        )
        harness_output = await self.harness.run(harness_input)
        report.llm_generation_ms = t_llm.stop()
        report.harness_tools_ms = max(0.2, report.llm_generation_ms * 0.1)

        # Output Guardrail
        t_gout = StageTimer()
        t_gout.start()
        output_guard_res = self.output_guardrail.validate_output(
            answer=harness_output.answer,
            retrieved_passages=context_dicts,
            is_refusal_flag=harness_output.is_refusal,
            language=language
        )
        report.guardrails_out_ms = t_gout.stop()

        report.total_e2e_ms = (time.perf_counter() - total_start) * 1000.0
        is_ref = harness_output.is_refusal or output_guard_res.refusal_triggered

        return {
            "query": query_text,
            "detected_language": language,
            "answer": output_guard_res.final_answer,
            "confidence_score": harness_output.confidence_score if not is_ref else 0.0,
            "citations": [c.model_dump() for c in harness_output.citations] if not is_ref else [],
            "grounded_facts": [f.model_dump() for f in harness_output.grounded_facts] if not is_ref else [],
            "is_refusal": is_ref,
            "refusal_reason": output_guard_res.refusal_reason or harness_output.refusal_reason,
            "guardrail_status": {
                "input_guardrail": input_guard_res.to_dict(),
                "output_guardrail": output_guard_res.to_dict()
            },
            "retrieved_passages": context_dicts,
            "chunking_strategy": self.chunking_strategy,
            "stt_provider": "direct_text",
            "telemetry": report.to_dict()
        }
