"""
Output Guardrails: Hallucination Detection, Context Grounding Check, and Ungrounded Refusal Engine.
"""

import re
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class OutputGuardrailResult:
    is_grounded: bool
    grounding_score: float
    hallucination_detected: bool
    refusal_triggered: bool
    final_answer: str
    refusal_reason: Optional[str] = None

    def to_dict(self):
        return {
            "is_grounded": self.is_grounded,
            "grounding_score": round(self.grounding_score, 3),
            "hallucination_detected": self.hallucination_detected,
            "refusal_triggered": self.refusal_triggered,
            "final_answer": self.final_answer,
            "refusal_reason": self.refusal_reason
        }


class OutputGuardrailEngine:
    """Validates factual grounding between generated answer and retrieved context."""

    def __init__(
        self,
        min_grounding_score: float = 0.30,
        min_retrieval_score: float = 0.25
    ):
        self.min_grounding_score = min_grounding_score
        self.min_retrieval_score = min_retrieval_score

    def _tokenize(self, text: str) -> set:
        words = re.findall(r'\w+', text.lower(), re.UNICODE)
        # Filter basic stop tokens
        stops = {"the", "a", "an", "is", "was", "in", "of", "and", "to", "का", "के", "की", "है", "हैं", "था", "में", "और", "से"}
        return {w for w in words if w not in stops and len(w) > 1}

    def _compute_token_overlap(self, answer: str, context_text: str) -> float:
        ans_tokens = self._tokenize(answer)
        if not ans_tokens:
            return 1.0
        ctx_tokens = self._tokenize(context_text)
        if not ctx_tokens:
            return 0.0

        overlap = ans_tokens.intersection(ctx_tokens)
        return len(overlap) / len(ans_tokens)

    def validate_output(
        self,
        answer: str,
        retrieved_passages: List[Dict[str, Any]],
        is_refusal_flag: bool = False,
        language: str = "en"
    ) -> OutputGuardrailResult:
        # If model already recognized that it must refuse:
        if is_refusal_flag:
            return OutputGuardrailResult(
                is_grounded=True,
                grounding_score=1.0,
                hallucination_detected=False,
                refusal_triggered=True,
                final_answer=answer,
                refusal_reason="Model self-declared missing context."
            )

        if not retrieved_passages:
            refusal_msg = "उपलब्ध संदर्भ के आधार पर मैं इस प्रश्न का उत्तर नहीं दे सकता।" if language == "hi" else "I cannot answer this question based on the retrieved context."
            return OutputGuardrailResult(
                is_grounded=False,
                grounding_score=0.0,
                hallucination_detected=True,
                refusal_triggered=True,
                final_answer=refusal_msg,
                refusal_reason="No context passages available."
            )

        # Concatenate context texts
        combined_context = " ".join([p.get("parent_text") or p.get("text", "") for p in retrieved_passages])
        top_score = max([p.get("score", 0.0) for p in retrieved_passages]) if retrieved_passages else 0.0

        overlap_ratio = self._compute_token_overlap(answer, combined_context)

        # Check thresholds
        if top_score < self.min_retrieval_score or overlap_ratio < self.min_grounding_score:
            logger.warning(
                f"Ungrounded answer detected: Top retrieval score={top_score:.3f} (min {self.min_retrieval_score}), "
                f"Overlap ratio={overlap_ratio:.3f} (min {self.min_grounding_score}). Refusing answer."
            )
            refusal_msg = "उपलब्ध संदर्भ के आधार पर मैं इस प्रश्न का उत्तर नहीं दे सकता।" if language == "hi" else "I cannot answer this question based on the retrieved context."
            return OutputGuardrailResult(
                is_grounded=False,
                grounding_score=overlap_ratio,
                hallucination_detected=True,
                refusal_triggered=True,
                final_answer=refusal_msg,
                refusal_reason=f"Insufficient context grounding (Overlap: {overlap_ratio:.2f}, Retrieval score: {top_score:.2f})"
            )

        return OutputGuardrailResult(
            is_grounded=True,
            grounding_score=overlap_ratio,
            hallucination_detected=False,
            refusal_triggered=False,
            final_answer=answer,
            refusal_reason=None
        )
