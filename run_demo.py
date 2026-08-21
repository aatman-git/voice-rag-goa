"""
Launcher script to run the Voice-Enabled RAG Application.
"""

import sys
import uvicorn
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import settings

if __name__ == "__main__":
    print("=" * 60)
    print(" 🚀 Launching Voice-Enabled RAG Application (<200ms)")
    print(" Dataset: MSMARCO-XI Multilingual")
    print(f" URL    : http://127.0.0.1:{settings.port}")
    print("=" * 60)

    uvicorn.run(
        "src.api.app:app",
        host=settings.host,
        port=settings.port,
        reload=False,
        log_level="info"
    )
