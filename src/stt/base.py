"""
Base STT Provider Interface and Transcription Result Model.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any


@dataclass
class TranscriptionResult:
    text: str
    language: str = "en"
    confidence: float = 1.0
    duration_ms: float = 0.0
    words: List[Dict[str, Any]] = field(default_factory=list)
    raw_response: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "language": self.language,
            "confidence": self.confidence,
            "duration_ms": self.duration_ms,
            "words": self.words
        }


class BaseSTTProvider(ABC):
    """Abstract interface for Speech-to-Text providers."""

    def __init__(self, provider_name: str):
        self.provider_name = provider_name

    @abstractmethod
    async def transcribe_audio(
        self,
        audio_bytes: bytes,
        language_code: Optional[str] = None,
        mime_type: str = "audio/wav"
    ) -> TranscriptionResult:
        """Transcribe raw audio bytes into text."""
        pass
