"""
ElevenLabs Speech-to-Text Provider
Documentation: https://elevenlabs.io/docs/api-reference/speech-to-text
"""

import time
import logging
import httpx
from typing import Optional
from .base import BaseSTTProvider, TranscriptionResult
from ..config import settings

logger = logging.getLogger(__name__)

ELEVENLABS_STT_URL = "https://api.elevenlabs.io/v1/speech-to-text"


class ElevenLabsSTTProvider(BaseSTTProvider):
    def __init__(
        self,
        api_key: Optional[str] = None,
        model_id: Optional[str] = None
    ):
        super().__init__(provider_name="elevenlabs")
        self.api_key = api_key or settings.elevenlabs_api_key
        self.model_id = model_id or settings.elevenlabs_model_id or "scribe_v1"

    async def transcribe_audio(
        self,
        audio_bytes: bytes,
        language_code: Optional[str] = None,
        mime_type: str = "audio/wav"
    ) -> TranscriptionResult:
        start_time = time.perf_counter()

        if not self.api_key or self.api_key.startswith("your_"):
            logger.warning("No valid ELEVENLABS_API_KEY found. Falling back to mock transcription.")
            duration_ms = (time.perf_counter() - start_time) * 1000
            return TranscriptionResult(
                text="What is retrieval augmented generation?",
                language=language_code or "en",
                confidence=0.97,
                duration_ms=duration_ms,
                raw_response={"mock": True, "note": "ElevenLabs API Key not configured"}
            )

        headers = {
            "xi-api-key": self.api_key
        }

        files = {
            "file": ("audio.wav", audio_bytes, mime_type)
        }

        data = {
            "model_id": self.model_id
        }
        if language_code:
            data["language_code"] = language_code

        async with httpx.AsyncClient(timeout=10.0) as client:
            try:
                response = await client.post(
                    ELEVENLABS_STT_URL,
                    headers=headers,
                    files=files,
                    data=data
                )
                response.raise_for_status()
                res_data = response.json()
                duration_ms = (time.perf_counter() - start_time) * 1000

                transcript = res_data.get("text", "")
                words = res_data.get("words", [])

                return TranscriptionResult(
                    text=transcript,
                    language=res_data.get("language_code", language_code or "en"),
                    confidence=0.96,
                    duration_ms=duration_ms,
                    words=words,
                    raw_response=res_data
                )
            except Exception as e:
                logger.error(f"ElevenLabs STT API request failed: {e}")
                duration_ms = (time.perf_counter() - start_time) * 1000
                raise RuntimeError(f"ElevenLabs STT failed: {e}")
