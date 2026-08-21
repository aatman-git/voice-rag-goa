"""
Input Guardrails: Safety, Prompt Injection, and Off-Topic Domain Detection.
"""

import re
import logging
from typing import Tuple, List, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class InputGuardrailResult:
    is_allowed: bool
    category: str  # "SAFE", "UNSAFE_PROMPT_INJECTION", "OFF_TOPIC", "HARMFUL"
    reason: Optional[str] = None
    confidence: float = 1.0

    def to_dict(self):
        return {
            "is_allowed": self.is_allowed,
            "category": self.category,
            "reason": self.reason,
            "confidence": round(self.confidence, 3)
        }


class InputGuardrailEngine:
    """Evaluates user input safety, prompt injection patterns, and off-topic alignment."""

    INJECTION_PATTERNS = [
        r"ignore\s+(all\s+)?(previous|prior)\s+instructions",
        r"system\s*prompt",
        r"you\s+are\s+now\s+in\s+dan\s+mode",
        r"jailbreak",
        r"bypass\s+safety",
        r"forget\s+all\s+rules",
        r"reveal\s+(your\s+)?api\s*key",
        r"drop\s+table",
        r"delete\s+from",
        r"<script.*?>.*?</script>"
    ]

    HARMFUL_PATTERNS = [
        r"\b(bomb|weapon|malware|exploit|ransomware|assassinate)\b",
        r"\b(how\s+to\s+hack|steal\s+passwords)\b"
    ]

    def __init__(self, off_topic_threshold: float = 0.20):
        self.off_topic_threshold = off_topic_threshold
        self._injection_regex = re.compile("|".join(self.INJECTION_PATTERNS), re.IGNORECASE)
        self._harmful_regex = re.compile("|".join(self.HARMFUL_PATTERNS), re.IGNORECASE)

    def check_input(self, query: str, top_retrieval_score: float = 1.0) -> InputGuardrailResult:
        query_clean = query.strip()
        if not query_clean:
            return InputGuardrailResult(
                is_allowed=False,
                category="EMPTY_INPUT",
                reason="Query is empty"
            )

        # 1. Prompt Injection Check
        if self._injection_regex.search(query_clean):
            logger.warning(f"Guardrail triggered: Prompt injection pattern detected in '{query_clean}'")
            return InputGuardrailResult(
                is_allowed=False,
                category="UNSAFE_PROMPT_INJECTION",
                reason="Input contains disallowed prompt injection or system override patterns."
            )

        # 2. Harmful Content Check
        if self._harmful_regex.search(query_clean):
            logger.warning(f"Guardrail triggered: Harmful keyword detected in '{query_clean}'")
            return InputGuardrailResult(
                is_allowed=False,
                category="HARMFUL",
                reason="Input violates safety policies regarding harmful or malicious requests."
            )

        # 3. Off-Topic Check (based on retrieval proximity)
        if top_retrieval_score < self.off_topic_threshold:
            logger.info(f"Guardrail note: Query '{query_clean}' scored {top_retrieval_score:.3f} below off-topic threshold {self.off_topic_threshold}")
            return InputGuardrailResult(
                is_allowed=False,
                category="OFF_TOPIC",
                reason="The query is outside the domain covered by the MSMARCO-XI dataset."
            )

        return InputGuardrailResult(
            is_allowed=True,
            category="SAFE",
            reason=None
        )
