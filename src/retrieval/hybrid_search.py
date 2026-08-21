"""
Hybrid Retrieval Engine combining Dense Vector Search and BM25 Sparse Search
using Reciprocal Rank Fusion (RRF).
"""

import math
import re
from typing import List, Dict, Any, Optional
from collections import Counter
from .vector_store import VectorStore, SearchResult
from ..chunking.base import Chunk


class BM25Index:
    """Fast, zero-dependency in-memory BM25 index."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus_size = 0
        self.avgdl = 0.0
        self.doc_freqs: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.doc_lens: List[int] = []
        self.doc_terms: List[Counter] = []
        self.chunks: List[Chunk] = []

    def _tokenize(self, text: str) -> List[str]:
        # Tokenize words across Latin and Indic scripts
        tokens = re.findall(r'\w+', text.lower(), re.UNICODE)
        return tokens

    def index(self, chunks: List[Chunk]):
        self.chunks = chunks
        self.corpus_size = len(chunks)
        if self.corpus_size == 0:
            return

        total_len = 0
        self.doc_terms = []
        self.doc_lens = []
        self.doc_freqs = Counter()

        for chunk in chunks:
            tokens = self._tokenize(chunk.text)
            self.doc_lens.append(len(tokens))
            total_len += len(tokens)
            term_counts = Counter(tokens)
            self.doc_terms.append(term_counts)
            for t in term_counts:
                self.doc_freqs[t] += 1

        self.avgdl = total_len / self.corpus_size if self.corpus_size > 0 else 1.0

        # Calculate IDF
        self.idf = {}
        for term, freq in self.doc_freqs.items():
            self.idf[term] = math.log(1.0 + (self.corpus_size - freq + 0.5) / (freq + 0.5))

    def search(self, query: str, top_k: int = 10) -> List[SearchResult]:
        if self.corpus_size == 0:
            return []

        q_tokens = self._tokenize(query)
        scores: List[float] = [0.0] * self.corpus_size

        for term in q_tokens:
            if term not in self.idf:
                continue
            idf = self.idf[term]
            for i in range(self.corpus_size):
                tf = self.doc_terms[i].get(term, 0)
                if tf > 0:
                    doc_len = self.doc_lens[i]
                    num = tf * (self.k1 + 1)
                    denom = tf + self.k1 * (1 - self.b + self.b * (doc_len / self.avgdl))
                    scores[i] += idf * (num / denom)

        ranked_indices = sorted(range(self.corpus_size), key=lambda i: scores[i], reverse=True)[:top_k]
        results = []
        for idx in ranked_indices:
            if scores[idx] > 0:
                results.append(SearchResult(
                    chunk=self.chunks[idx],
                    score=float(scores[idx]),
                    parent_text=self.chunks[idx].parent_text
                ))
        return results


class HybridSearchEngine:
    """Performs Reciprocal Rank Fusion between Dense Vector Search and BM25."""

    def __init__(self, vector_store: VectorStore, rrf_k: int = 60):
        self.vector_store = vector_store
        self.bm25 = BM25Index()
        self.rrf_k = rrf_k

    def index_chunks(self, chunks: List[Chunk]):
        self.vector_store.add_chunks(chunks)
        self.bm25.index(chunks)

    def search(
        self,
        query: str,
        top_k: int = 4,
        dense_weight: float = 0.6,
        sparse_weight: float = 0.4
    ) -> List[SearchResult]:
        dense_results = self.vector_store.search(query, top_k=top_k * 2)
        sparse_results = self.bm25.search(query, top_k=top_k * 2)

        # Reciprocal Rank Fusion
        rrf_scores: Dict[str, float] = {}
        item_map: Dict[str, SearchResult] = {}

        for rank, res in enumerate(dense_results):
            cid = res.chunk.chunk_id
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + dense_weight * (1.0 / (self.rrf_k + rank + 1))
            item_map[cid] = res

        for rank, res in enumerate(sparse_results):
            cid = res.chunk.chunk_id
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + sparse_weight * (1.0 / (self.rrf_k + rank + 1))
            if cid not in item_map:
                item_map[cid] = res

        sorted_cids = sorted(rrf_scores.keys(), key=lambda k: rrf_scores[k], reverse=True)[:top_k]
        final_results = []
        for cid in sorted_cids:
            res = item_map[cid]
            res.score = float(rrf_scores[cid] * 100.0)  # normalized visual score
            final_results.append(res)

        return final_results
