"""
STT Package providing Sarvam AI and ElevenLabs providers with factory method.
"""

from typing import Dict, Type
from .base import BaseSTTProvider, TranscriptionResult
from .sarvam_stt import SarvamSTTProvider
from .elevenlabs_stt import ElevenLabsSTTProvider
from .audio_utils import decode_base64_audio, create_synthetic_wav

STT_REGISTRY: Dict[str, Type[BaseSTTProvider]] = {
    "sarvam": SarvamSTTProvider,
    "elevenlabs": ElevenLabsSTTProvider
}


def get_stt_provider(provider_name: str = "sarvam", **kwargs) -> BaseSTTProvider:
    provider_clean = provider_name.lower().strip()
    if provider_clean not in STT_REGISTRY:
        raise ValueError(
            f"Unknown STT provider '{provider_name}'. "
            f"Available providers: {list(STT_REGISTRY.keys())}"
        )
    return STT_REGISTRY[provider_clean](**kwargs)


__all__ = [
    "BaseSTTProvider",
    "TranscriptionResult",
    "SarvamSTTProvider",
    "ElevenLabsSTTProvider",
    "get_stt_provider",
    "decode_base64_audio",
    "create_synthetic_wav"
]
