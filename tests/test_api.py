"""
Integration tests for FastAPI endpoints.
"""

import pytest
from fastapi.testclient import TestClient
from src.api.app import app
from src.stt.audio_utils import create_synthetic_wav

client = TestClient(app)


def test_index_page():
    response = client.get("/")
    assert response.status_code == 200
    assert "Voice-Enabled" in response.text


def test_config_endpoint():
    response = client.get("/api/config")
    assert response.status_code == 200
    data = response.json()
    assert "stt_provider" in data
    assert "current_strategy" in data
    assert "available_strategies" in data


def test_switch_strategy_endpoint():
    response = client.post("/api/strategy", data={"strategy": "semantic"})
    assert response.status_code == 200
    data = response.json()
    assert data["current_strategy"] == "semantic"


def test_text_query_endpoint():
    response = client.post(
        "/api/query/text",
        json={"query": "What is Retrieval-Augmented Generation?", "language": "en"}
    )
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert "telemetry" in data
    assert data["telemetry"]["total_e2e_ms"] >= 0


def test_voice_query_endpoint():
    wav_bytes = create_synthetic_wav(duration_sec=0.2)
    response = client.post(
        "/api/query/voice",
        files={"audio": ("sample.wav", wav_bytes, "audio/wav")},
        data={"language": "hi-IN", "strategy": "hierarchical"}
    )
    assert response.status_code == 200
    data = response.json()
    assert "query" in data
    assert "telemetry" in data
    assert data["telemetry"]["stt_ms"] >= 0
