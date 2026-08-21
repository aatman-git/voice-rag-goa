"""
Audio Utilities: Base64 decoding, format conversions, synthetic tone generator.
"""

import base64
import io
import wave
import struct
import math
from typing import Tuple


def decode_base64_audio(data_str: str) -> Tuple[bytes, str]:
    """Extract raw bytes and mime type from data URI or plain base64."""
    mime_type = "audio/wav"
    if "," in data_str:
        header, b64_data = data_str.split(",", 1)
        if "data:" in header and ";base64" in header:
            mime_type = header.split("data:")[1].split(";base64")[0]
    else:
        b64_data = data_str

    audio_bytes = base64.b64decode(b64_data)
    return audio_bytes, mime_type


def create_synthetic_wav(duration_sec: float = 0.5, freq: float = 440.0) -> bytes:
    """Generate in-memory synthetic 16kHz mono PCM WAV audio for benchmarking/tests."""
    sample_rate = 16000
    num_samples = int(sample_rate * duration_sec)
    buffer = io.BytesIO()
    
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)  # mono
        wav_file.setsampwidth(2)  # 16-bit
        wav_file.setframerate(sample_rate)
        
        for i in range(num_samples):
            val = int(32767.0 * 0.5 * math.sin(2.0 * math.pi * freq * i / sample_rate))
            data = struct.pack("<h", val)
            wav_file.writeframes(data)

    return buffer.getvalue()
