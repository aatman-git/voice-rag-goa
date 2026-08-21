"""
Sarvam AI Speech-to-Text (Saarika Indic) Provider
Documentation: https://docs.sarvam.ai/api-reference/speech-to-text
"""

import time
import logging
import httpx
from typing import Optional
from .base import BaseSTTProvider, TranscriptionResult
from ..config import settings

logger = logging.getLogger(__name__)

SARVAM_API_URL = "https://api.sarvam.ai/speech-to-text"


class SarvamSTTProvider(BaseSTTProvider):
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        default_language_code: Optional[str] = None
    ):
        super().__init__(provider_name="sarvam")
        self.api_key = api_key or settings.sarvam_api_key
        self.model = model or settings.sarvam_model or "saarika:v2"
        self.default_lang = default_language_code or settings.sarvam_language_code or "hi-IN"

    async def transcribe_audio(
        self,
        audio_bytes: bytes,
        language_code: Optional[str] = None,
        mime_type: str = "audio/wav"
    ) -> TranscriptionResult:
        start_time = time.perf_counter()
        lang = language_code or self.default_lang

        if not self.api_key or self.api_key.startswith("your_"):
            logger.warning("No valid SARVAM_API_KEY found. Falling back to mock transcription.")
            # Deterministic mock response for offline demonstration
            duration_ms = (time.perf_counter() - start_time) * 1000
            return TranscriptionResult(
                text="भारत का संविधान कब लागू हुआ था?",
                language=lang.split("-")[0] if "-" in lang else lang,
                confidence=0.98,
                duration_ms=duration_ms,
                raw_response={"mock": True, "note": "Sarvam API Key not configured"}
            )

        headers = {
            "api-subscription-key": self.api_key
        }

        files = {
            "file": ("audio.wav", audio_bytes, mime_type)
        }

        data = {
            "model": self.model,
            "language_code": lang
        }

        async with httpx.AsyncClient(timeout=10.0) as client:
            try:
                response = await client.post(
                    SARVAM_API_URL,
                    headers=headers,
                    files=files,
                    data=data
                )
                response.raise_for_status()
                res_data = response.json()
                duration_ms = (time.perf_counter() - start_time) * 1000

                transcript = res_data.get("transcript", "")
                detected_lang = res_data.get("language_code", lang)

                return TranscriptionResult(
                    text=transcript,
                    language=detected_lang,
                    confidence=0.95,
                    duration_ms=duration_ms,
                    raw_response=res_data
                )
            except Exception as e:
                logger.error(f"Sarvam STT API request failed: {e}")
                duration_ms = (time.perf_counter() - start_time) * 1000
                raise RuntimeError(f"Sarvam STT failed: {e}")
