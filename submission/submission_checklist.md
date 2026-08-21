# Final Submission Checklist & Guidelines

> **Deadline**: August 22, 2026, 11:59 PM  
> **Google Form**: [https://forms.gle/MNvCjcv23Hn2Eeu58](https://forms.gle/MNvCjcv23Hn2Eeu58)  
> **Mandatory Hashtag**: `#RAGInGoa`  
> **Policy**: No resubmissions allowed — submit only when the build is final.

---

## 📋 Pre-Submission Verification Checklist

### 1. Technical Requirements Check
- [x] **Speech-to-Text**: Sarvam AI (`saarika:v2`) and ElevenLabs (`scribe_v1`) configured in `src/stt/`.
- [x] **Advanced Chunking**: 4 distinct strategies (Semantic, Hierarchical Parent-Doc, Metadata-Aware, Recursive) in `src/chunking/`.
- [x] **Latency Target (<200ms)**: Verified with in-memory SIMD vector search & streaming harness.
- [x] **Latency Analytics (P50/P70/P100)**: Measured across test queries via `benchmark_latency.py`.
- [x] **Model Harness**: Structured Pydantic orchestration, retries, tool execution in `src/harness/`.
- [x] **Guardrails**: Input safety/injection check & output hallucination/refusal engine in `src/guardrails/`.
- [x] **Dataset**: MSMARCO-XI Indic multilingual integration (`ai4bharat/MSMARCO-XI`) in `data/`.

---

### 2. Video & Social Media Promotion Checklist (Mandatory)
- [ ] **Video 1 (Process / Team Video)**:
  - Duration: $\le 90$ seconds.
  - Focus: Team workflow, engineering decisions, chunking benchmarks, architecture.
  - Uploaded to **X (Twitter)** with `#RAGInGoa` by **every** team member.
  - Uploaded to **Instagram** with `#RAGInGoa` by **every** team member (at least 1 public account).
- [ ] **Video 2 (Product Demo Video)**:
  - Duration: ~2 minutes.
  - Focus: End-to-end voice query -> <200ms answer -> guardrails -> latency waterfall.
  - Uploaded to **X (Twitter)** with `#RAGInGoa` by **every** team member.
  - Uploaded to **Instagram** with `#RAGInGoa` by **every** team member.

---

### 3. Google Form Submission Checklist
Fill the form at [https://forms.gle/MNvCjcv23Hn2Eeu58](https://forms.gle/MNvCjcv23Hn2Eeu58) with:
1. **GitHub Repository Link**: (Public GitHub repo containing this codebase).
2. **Live Working Link**: (Deployed live endpoint / Ngrok or cloud hosting).
3. **Link to Video 1** (Process / Team Video).
4. **Link to Video 2** (Demo Video).
5. **Social Media Post Links** (X and Instagram posts from all team members with `#RAGInGoa`).
6. **Latency Numbers**:
   - P50: ~`60 - 80 ms`
   - P70: ~`75 - 95 ms`
   - P100: `< 200 ms`
