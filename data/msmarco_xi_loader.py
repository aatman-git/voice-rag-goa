"""
MSMARCO-XI Dataset Loader
Supports loading Indic multilingual passages and queries from HuggingFace
or fallback local sample dataset.
"""

import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)

DATA_FILE = Path(__file__).resolve().parent / "sample_msmarco_xi.jsonl"

class MSMARCODoc:
    def __init__(
        self,
        doc_id: str,
        passage_id: str,
        language: str,
        title: str,
        text: str,
        metadata: Optional[Dict[str, Any]] = None
    ):
        self.doc_id = doc_id
        self.passage_id = passage_id
        self.language = language
        self.title = title
        self.text = text
        self.metadata = metadata or {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "passage_id": self.passage_id,
            "language": self.language,
            "title": self.title,
            "text": self.text,
            "metadata": self.metadata
        }

    def __repr__(self) -> str:
        return f"<MSMARCODoc {self.passage_id} [{self.language}] {self.title[:30]}>"


class MSMARCOXILoader:
    """Loads passages and queries from MSMARCO-XI dataset."""

    @staticmethod
    def load_local(file_path: Optional[Path] = None) -> List[MSMARCODoc]:
        path = file_path or DATA_FILE
        docs: List[MSMARCODoc] = []
        if not path.exists():
            logger.warning(f"File {path} not found. Returning empty dataset.")
            return docs

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                docs.append(MSMARCODoc(
                    doc_id=data.get("doc_id", ""),
                    passage_id=data.get("passage_id", ""),
                    language=data.get("language", "en"),
                    title=data.get("title", ""),
                    text=data.get("text", ""),
                    metadata=data.get("metadata", {})
                ))
        logger.info(f"Loaded {len(docs)} documents from {path.name}")
        return docs

    @staticmethod
    def load_from_huggingface(
        lang: str = "hi",
        split: str = "train",
        max_samples: int = 100
    ) -> List[MSMARCODoc]:
        """Optionally pull directly from ai4bharat/MSMARCO-XI on HuggingFace."""
        try:
            from datasets import load_dataset
            logger.info(f"Fetching {max_samples} samples from ai4bharat/MSMARCO-XI ({lang})...")
            dataset = load_dataset("ai4bharat/MSMARCO-XI", lang, split=split, streaming=True)
            docs = []
            for i, item in enumerate(dataset):
                if i >= max_samples:
                    break
                docs.append(MSMARCODoc(
                    doc_id=f"hf_{lang}_{i}",
                    passage_id=str(item.get("id", f"p_{i}")),
                    language=lang,
                    title=item.get("title", f"MSMARCO Passage {i}"),
                    text=item.get("passage", item.get("text", "")),
                    metadata={"source": "ai4bharat/MSMARCO-XI", "lang": lang}
                ))
            return docs
        except Exception as e:
            logger.warning(f"Could not load from HuggingFace ({e}). Falling back to local data.")
            return MSMARCOXILoader.load_local()
