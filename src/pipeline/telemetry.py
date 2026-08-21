"""
High-Resolution Latency Telemetry & Analytics Module.
Calculates P50, P70, P90, P99, P100 across test queries.
"""

import time
import numpy as np
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field


@dataclass
class StageTimer:
    start_time: float = 0.0
    end_time: float = 0.0
    duration_ms: float = 0.0

    def start(self):
        self.start_time = time.perf_counter()

    def stop(self) -> float:
        self.end_time = time.perf_counter()
        self.duration_ms = (self.end_time - self.start_time) * 1000.0
        return self.duration_ms


@dataclass
class PipelineLatencyReport:
    stt_ms: float = 0.0
    guardrails_in_ms: float = 0.0
    embedding_ms: float = 0.0
    retrieval_ms: float = 0.0
    harness_tools_ms: float = 0.0
    llm_generation_ms: float = 0.0
    guardrails_out_ms: float = 0.0
    total_e2e_ms: float = 0.0
    target_met_200ms: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stt_ms": round(self.stt_ms, 2),
            "guardrails_in_ms": round(self.guardrails_in_ms, 2),
            "embedding_ms": round(self.embedding_ms, 2),
            "retrieval_ms": round(self.retrieval_ms, 2),
            "harness_tools_ms": round(self.harness_tools_ms, 2),
            "llm_generation_ms": round(self.llm_generation_ms, 2),
            "guardrails_out_ms": round(self.guardrails_out_ms, 2),
            "total_e2e_ms": round(self.total_e2e_ms, 2),
            "target_met_200ms": self.total_e2e_ms < 200.0
        }


class LatencyAggregator:
    """Aggregates latency across multiple query runs to calculate P50, P70, P90, P100."""

    def __init__(self):
        self.records: List[PipelineLatencyReport] = []

    def add_record(self, report: PipelineLatencyReport):
        self.records.append(report)

    def compute_percentiles(self) -> Dict[str, Any]:
        if not self.records:
            return {"count": 0}

        totals = [r.total_e2e_ms for r in self.records]
        stt_vals = [r.stt_ms for r in self.records]
        retrieval_vals = [r.retrieval_ms for r in self.records]
        embedding_vals = [r.embedding_ms for r in self.records]
        llm_vals = [r.llm_generation_ms for r in self.records]
        guardrail_vals = [r.guardrails_in_ms + r.guardrails_out_ms for r in self.records]

        def get_p(arr: List[float]) -> Dict[str, float]:
            return {
                "min": round(float(np.min(arr)), 2),
                "p50": round(float(np.percentile(arr, 50)), 2),
                "p70": round(float(np.percentile(arr, 70)), 2),
                "p90": round(float(np.percentile(arr, 90)), 2),
                "p99": round(float(np.percentile(arr, 99)), 2),
                "p100_max": round(float(np.max(arr)), 2),
                "mean": round(float(np.mean(arr)), 2)
            }

        return {
            "total_queries": len(self.records),
            "target_sla_under_200ms_percent": round(100.0 * sum(1 for t in totals if t < 200.0) / len(totals), 2),
            "total_latency_breakdown": get_p(totals),
            "stt_percentiles": get_p(stt_vals),
            "embedding_percentiles": get_p(embedding_vals),
            "retrieval_percentiles": get_p(retrieval_vals),
            "llm_percentiles": get_p(llm_vals),
            "guardrail_percentiles": get_p(guardrail_vals)
        }
