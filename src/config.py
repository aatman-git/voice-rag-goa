import os
from pathlib import Path
from dataclasses import dataclass
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

@dataclass
class Settings:
    # STT Settings
    stt_provider: str = os.getenv("STT_PROVIDER", "sarvam")  # "sarvam", "elevenlabs", "mock"
    sarvam_api_key: str = os.getenv("SARVAM_API_KEY", "")
    sarvam_model: str = os.getenv("SARVAM_MODEL", "saarika:v2")
    sarvam_language_code: str = os.getenv("SARVAM_LANGUAGE_CODE", "hi-IN")
    
    elevenlabs_api_key: str = os.getenv("ELEVENLABS_API_KEY", "")
    elevenlabs_model_id: str = os.getenv("ELEVENLABS_MODEL_ID", "scribe_v1")
    
    # LLM Settings
    llm_provider: str = os.getenv("LLM_PROVIDER", "mock")  # "groq", "gemini", "cerebras", "openai", "mock"
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    cerebras_api_key: str = os.getenv("CEREBRAS_API_KEY", "")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    
    # RAG & Chunking
    default_chunking_strategy: str = os.getenv("DEFAULT_CHUNKING_STRATEGY", "hierarchical")
    embedding_model_name: str = os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
    max_retrieval_top_k: int = int(os.getenv("MAX_RETRIEVAL_TOP_K", "4"))
    
    # Guardrails
    grounding_similarity_threshold: float = float(os.getenv("GROUNDING_SIMILARITY_THRESHOLD", "0.35"))
    off_topic_threshold: float = float(os.getenv("OFF_TOPIC_THRESHOLD", "0.20"))
    
    # Server
    host: str = os.getenv("SERVER_HOST", "0.0.0.0")
    port: int = int(os.getenv("SERVER_PORT", "8000"))

settings = Settings()
