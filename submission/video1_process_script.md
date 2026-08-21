# Video 1 — Team / Process Video Script (90 Seconds)

> **Submission Requirement**: 90-second video demonstrating *how your team built the system* (process, architecture, decisions, debugging, benchmarking), not just the product output.

---

## 🎬 Video Storyboard & Script Breakdown (Total: 90 Seconds)

### [0:00 - 0:15] — Introduction & The Engineering Challenge
- **Visual**: Camera on team members / screen showing the architecture diagram and latency target: `< 200ms` on `ai4bharat/MSMARCO-XI`.
- **Speaker 1**:
  > *"Hey everyone! We're building a voice-enabled RAG pipeline targeting under 200ms end-to-end latency on the Indic MSMARCO-XI dataset. Today, we'll take you behind the scenes of our engineering process."*

---

### [0:15 - 0:35] — Step 1: Solving the Chunking Bottleneck
- **Visual**: Screen recording showing `src/chunking/` with Semantic, Hierarchical Parent-Document, Metadata-Aware, and Recursive chunkers.
- **Speaker 2**:
  > *"First, we realized naive fixed-size chunking hurts multilingual retrieval. We engineered four distinct strategies: Semantic chunking for sentence boundaries, and Hierarchical Parent-Document chunking where small child vectors ensure pinpoint retrieval while full parent contexts ground the answer without losing context."*

---

### [0:35 - 0:55] — Step 2: Hitting the <200ms Latency SLA
- **Visual**: Running `benchmark_latency.py` showing P50, P70, P100 telemetry table and SIMD vector dot products in memory.
- **Speaker 1 / 3**:
  > *"To crush the 200ms barrier, we built an in-memory SIMD cosine index with BM25 Reciprocal Rank Fusion, paired with quantized multilingual embeddings. Look at our terminal benchmark: P50 latency is under 15ms for retrieval and end-to-end P50 is under 80ms!"*

---

### [0:55 - 1:15] — Step 3: Guardrails & Model Harness
- **Visual**: Code walkthrough of `src/harness/model_harness.py` (Pydantic schema, tool calls) and `src/guardrails/output_guardrails.py` (grounding check & ungrounded refusals).
- **Speaker 2 / 3**:
  > *"We didn't just throw raw prompts at the model. We wrapped it in a structured Pydantic harness with automated retries and tool execution. We also added strict input and output guardrails: if retrieved context confidence drops below threshold, the system explicitly refuses to hallucinate."*

---

### [1:15 - 1:30] — Conclusion & Submission Wrap-Up
- **Visual**: All team members on camera; quick glance at the voice web dashboard running live.
- **Team in Unison**:
  > *"From voice input to sub-200ms grounded answers in Indic languages, that's our build for #RAGInGoa. Thanks for watching!"*

---

## 📱 Promotion Checklist for Video 1
- [ ] Post on **X (Twitter)** by every team member with tag `#RAGInGoa`.
- [ ] Post on **Instagram** (Reel / Post) by every team member with tag `#RAGInGoa` (at least 1 public profile).
- [ ] Verify video duration is $\le 90$ seconds.
