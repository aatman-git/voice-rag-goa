"""
FastAPI Server for Voice-Enabled RAG System with Real-Time Telemetry.
"""

import os
import json
import logging
from pathlib import Path
from typing import Optional, Dict, Any
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from ..config import settings
from ..pipeline.rag_pipeline import VoiceRAGPipeline
from ..stt.audio_utils import decode_base64_audio
from ..chunking import CHUNKER_REGISTRY

logger = logging.getLogger("uvicorn")

app = FastAPI(
    title="Voice-Enabled RAG API",
    description="Voice-to-Text RAG System with <200ms Latency on MSMARCO-XI Dataset",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global pipeline instance
pipeline = VoiceRAGPipeline()

STATIC_DIR = Path(__file__).resolve().parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class TextQueryRequest(BaseModel):
    query: str
    language: str = "en"
    strategy: Optional[str] = None


class Base64VoiceRequest(BaseModel):
    audio_base64: str
    language: Optional[str] = "hi-IN"
    mime_type: Optional[str] = "audio/wav"
    strategy: Optional[str] = None


@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        with open(index_file, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse("<h1>Voice-Enabled RAG Server Active</h1><p>UI loading...</p>")


@app.get("/api/config")
async def get_configuration():
    return {
        "stt_provider": pipeline.stt_provider_name,
        "current_strategy": pipeline.chunking_strategy,
        "available_strategies": list(CHUNKER_REGISTRY.keys()),
        "llm_provider": pipeline.harness.primary_provider_name,
        "total_indexed_chunks": len(pipeline.vector_store.chunks)
    }


@app.post("/api/strategy")
async def set_strategy(strategy: str = Form(...)):
    try:
        pipeline.switch_chunking_strategy(strategy)
        return {
            "status": "success",
            "current_strategy": pipeline.chunking_strategy,
            "indexed_chunks": len(pipeline.vector_store.chunks)
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/query/voice")
async def process_voice_upload(
    audio: UploadFile = File(...),
    language: Optional[str] = Form("hi-IN"),
    strategy: Optional[str] = Form(None)
):
    if strategy and strategy != pipeline.chunking_strategy:
        pipeline.switch_chunking_strategy(strategy)

    try:
        audio_bytes = await audio.read()
        mime = audio.content_type or "audio/wav"
        result = await pipeline.process_voice_query(
            audio_data=audio_bytes,
            mime_type=mime,
            language_code=language
        )
        return JSONResponse(content=result)
    except Exception as e:
        logger.error(f"Voice query processing error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/query/voice-base64")
async def process_voice_base64(req: Base64VoiceRequest):
    if req.strategy and req.strategy != pipeline.chunking_strategy:
        pipeline.switch_chunking_strategy(req.strategy)

    try:
        audio_bytes, mime = decode_base64_audio(req.audio_base64)
        result = await pipeline.process_voice_query(
            audio_data=audio_bytes,
            mime_type=req.mime_type or mime,
            language_code=req.language
        )
        return JSONResponse(content=result)
    except Exception as e:
        logger.error(f"Base64 voice processing error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/query/text")
async def process_text_endpoint(req: TextQueryRequest):
    if req.strategy and req.strategy != pipeline.chunking_strategy:
        pipeline.switch_chunking_strategy(req.strategy)

    try:
        result = await pipeline.process_text_query(
            query_text=req.query,
            language=req.language
        )
        return JSONResponse(content=result)
    except Exception as e:
        logger.error(f"Text query processing error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/benchmark/latest")
async def get_latest_benchmark():
    report_file = Path(__file__).resolve().parent.parent.parent / "latency_benchmark_report.json"
    if report_file.exists():
        with open(report_file, "r", encoding="utf-8") as f:
            return JSONResponse(content=json.load(f))
    return JSONResponse(content={"status": "No benchmark report generated yet. Run benchmark_latency.py"})
