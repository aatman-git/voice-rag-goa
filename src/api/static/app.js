// Voice RAG Frontend Controller

let mediaRecorder = null;
let audioChunks = [];
let audioContext = null;
let analyser = null;
let animFrameId = null;
let isRecording = false;

const micBtn = document.getElementById("mic-btn");
const voiceStatus = document.getElementById("voice-status");
const waveformCanvas = document.getElementById("waveform");
const canvasCtx = waveformCanvas.getContext("2d");
const strategySelect = document.getElementById("strategy-select");
const queryInput = document.getElementById("query-input");
const sendTextBtn = document.getElementById("send-text-btn");
const answerText = document.getElementById("answer-text");
const transcribedText = document.getElementById("transcribed-text");
const ttsBtn = document.getElementById("tts-btn");

// Telemetry & Guardrail Elements
const totalLatencyVal = document.getElementById("total-latency-val");
const slaBadge = document.getElementById("sla-badge");
const msStt = document.getElementById("ms-stt");
const msRet = document.getElementById("ms-ret");
const msGuard = document.getElementById("ms-guard");
const msLlm = document.getElementById("ms-llm");
const barStt = document.getElementById("bar-stt");
const barRet = document.getElementById("bar-ret");
const barGuard = document.getElementById("bar-guard");
const barLlm = document.getElementById("bar-llm");

const guardInputVal = document.getElementById("guard-input-val");
const guardGroundingVal = document.getElementById("guard-grounding-val");
const guardRefusalVal = document.getElementById("guard-refusal-val");
const passageCount = document.getElementById("passage-count");
const passagesList = document.getElementById("passages-list");

// Draw idle waveform
function drawIdleWaveform() {
  canvasCtx.clearRect(0, 0, waveformCanvas.width, waveformCanvas.height);
  canvasCtx.lineWidth = 2;
  canvasCtx.strokeStyle = "rgba(56, 189, 248, 0.4)";
  canvasCtx.beginPath();
  const sliceWidth = waveformCanvas.width / 40;
  let x = 0;
  for (let i = 0; i < 40; i++) {
    const y = waveformCanvas.height / 2 + Math.sin(i * 0.4 + Date.now() * 0.003) * 4;
    if (i === 0) canvasCtx.moveTo(x, y);
    else canvasCtx.lineTo(x, y);
    x += sliceWidth;
  }
  canvasCtx.stroke();
  if (!isRecording) {
    animFrameId = requestAnimationFrame(drawIdleWaveform);
  }
}
drawIdleWaveform();

// Audio Waveform Visualizer
function visualizeLiveAudio() {
  if (!analyser || !isRecording) return;
  const bufferLength = analyser.frequencyBinCount;
  const dataArray = new Uint8Array(bufferLength);
  analyser.getByteTimeDomainData(dataArray);

  canvasCtx.fillStyle = "rgba(11, 15, 25, 0.3)";
  canvasCtx.fillRect(0, 0, waveformCanvas.width, waveformCanvas.height);

  canvasCtx.lineWidth = 2;
  canvasCtx.strokeStyle = "#38bdf8";
  canvasCtx.beginPath();

  const sliceWidth = (waveformCanvas.width * 1.0) / bufferLength;
  let x = 0;

  for (let i = 0; i < bufferLength; i++) {
    const v = dataArray[i] / 128.0;
    const y = (v * waveformCanvas.height) / 2;
    if (i === 0) canvasCtx.moveTo(x, y);
    else canvasCtx.lineTo(x, y);
    x += sliceWidth;
  }

  canvasCtx.lineTo(waveformCanvas.width, waveformCanvas.height / 2);
  canvasCtx.stroke();

  requestAnimationFrame(visualizeLiveAudio);
}

// Microphone toggle
micBtn.addEventListener("click", async () => {
  if (!isRecording) {
    startRecording();
  } else {
    stopRecording();
  }
});

async function startRecording() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    audioContext = new (window.AudioContext || window.webkitAudioContext)();
    analyser = audioContext.createAnalyser();
    const source = audioContext.createMediaStreamSource(stream);
    source.connect(analyser);
    analyser.fftSize = 256;

    mediaRecorder = new MediaRecorder(stream);
    audioChunks = [];

    mediaRecorder.ondataavailable = (e) => {
      if (e.data.size > 0) audioChunks.push(e.data);
    };

    mediaRecorder.onstop = async () => {
      const audioBlob = new Blob(audioChunks, { type: "audio/wav" });
      await sendVoiceQuery(audioBlob);
      stream.getTracks().forEach((track) => track.stop());
    };

    mediaRecorder.start();
    isRecording = true;
    micBtn.classList.add("recording");
    voiceStatus.textContent = "Listening... Click mic again to stop.";
    visualizeLiveAudio();
  } catch (err) {
    console.error("Mic access failed:", err);
    voiceStatus.textContent = "Mic access denied or unavailable. Use text prompt.";
  }
}

function stopRecording() {
  if (mediaRecorder && isRecording) {
    mediaRecorder.stop();
    isRecording = false;
    micBtn.classList.remove("recording");
    voiceStatus.textContent = "Transcribing & Processing Pipeline...";
    drawIdleWaveform();
  }
}

// Send Voice Query
async function sendVoiceQuery(blob) {
  const formData = new FormData();
  formData.append("audio", blob, "voice.wav");
  formData.append("strategy", strategySelect.value);

  const startReq = performance.now();
  try {
    const res = await fetch("/api/query/voice", {
      method: "POST",
      body: formData,
    });
    const data = await res.json();
    renderPipelineResponse(data);
  } catch (e) {
    console.error(e);
    answerText.textContent = "Error executing voice query: " + e.message;
  } finally {
    voiceStatus.textContent = "Tap microphone to speak question";
  }
}

// Send Text Query
async function sendTextQuery(text, lang = "en") {
  if (!text.trim()) return;
  answerText.textContent = "Retrieving from MSMARCO-XI & generating grounded response...";
  transcribedText.textContent = text;

  try {
    const res = await fetch("/api/query/text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query: text,
        language: lang,
        strategy: strategySelect.value,
      }),
    });
    const data = await res.json();
    renderPipelineResponse(data);
  } catch (e) {
    console.error(e);
    answerText.textContent = "Error executing query: " + e.message;
  }
}

sendTextBtn.addEventListener("click", () => {
  sendTextQuery(queryInput.value);
});

queryInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") sendTextQuery(queryInput.value);
});

// Sample Chips
document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    const q = chip.getAttribute("data-query");
    const lang = chip.getAttribute("data-lang") || "en";
    queryInput.value = q;
    sendTextQuery(q, lang);
  });
});

// Render Response & Latency
function renderPipelineResponse(data) {
  transcribedText.textContent = data.query || "Voice input parsed";
  answerText.textContent = data.answer || "No response produced.";

  const tel = data.telemetry || {};
  const total = tel.total_e2e_ms || 0;
  totalLatencyVal.textContent = `${total.toFixed(2)} ms`;

  // SLA badge
  if (total < 200) {
    slaBadge.className = "badge badge-success";
    slaBadge.textContent = "✓ <200ms SLA PASSED";
    totalLatencyVal.style.color = "#34d399";
  } else {
    slaBadge.className = "badge badge-warning";
    slaBadge.textContent = "⚠ >200ms";
    totalLatencyVal.style.color = "#fbbf24";
  }

  // Telemetry row values
  msStt.textContent = `${(tel.stt_ms || 0).toFixed(1)} ms`;
  msRet.textContent = `${(tel.retrieval_ms || 0).toFixed(1)} ms`;
  const guardTotal = (tel.guardrails_in_ms || 0) + (tel.guardrails_out_ms || 0);
  msGuard.textContent = `${guardTotal.toFixed(1)} ms`;
  msLlm.textContent = `${(tel.llm_generation_ms || 0).toFixed(1)} ms`;

  // Telemetry bars (normalize against total or max 200ms)
  const maxBase = Math.max(total, 50);
  barStt.style.width = `${Math.min(100, ((tel.stt_ms || 0) / maxBase) * 100)}%`;
  barRet.style.width = `${Math.min(100, ((tel.retrieval_ms || 0) / maxBase) * 100)}%`;
  barGuard.style.width = `${Math.min(100, (guardTotal / maxBase) * 100)}%`;
  barLlm.style.width = `${Math.min(100, ((tel.llm_generation_ms || 0) / maxBase) * 100)}%`;

  // Guardrails Panel
  const gIn = data.guardrail_status?.input_guardrail;
  if (gIn) {
    guardInputVal.textContent = gIn.is_allowed ? "PASS (Safe)" : `BLOCKED (${gIn.category})`;
    guardInputVal.style.color = gIn.is_allowed ? "#34d399" : "#f87171";
  }

  const gOut = data.guardrail_status?.output_guardrail;
  if (gOut) {
    const scorePct = Math.round((gOut.grounding_score || 0) * 100);
    guardGroundingVal.textContent = `${scorePct}% Grounded`;
    guardGroundingVal.style.color = gOut.is_grounded ? "#34d399" : "#fbbf24";

    if (gOut.refusal_triggered || data.is_refusal) {
      guardRefusalVal.textContent = "REFUSAL TRIGGERED";
      guardRefusalVal.style.color = "#f87171";
    } else {
      guardRefusalVal.textContent = "Grounded (No Refusal)";
      guardRefusalVal.style.color = "#34d399";
    }
  }

  // Passages
  const passages = data.retrieved_passages || [];
  passageCount.textContent = passages.length;
  passagesList.innerHTML = "";

  passages.forEach((p, idx) => {
    const card = document.createElement("div");
    card.className = "passage-card";
    const title = p.metadata?.title || p.title || "Passage " + (idx + 1);
    const score = p.score !== undefined ? (p.score / (p.score > 1 ? 100 : 1)).toFixed(3) : "N/A";
    card.innerHTML = `
      <div class="passage-header">
        <span>#${idx + 1} [${p.chunk_id || p.doc_id}] ${title}</span>
        <span>Sim: ${score}</span>
      </div>
      <div class="passage-text">${p.parent_text || p.text}</div>
    `;
    passagesList.appendChild(card);
  });
}

// Text-to-Speech answer playback
ttsBtn.addEventListener("click", () => {
  const text = answerText.textContent;
  if (!text) return;
  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  window.speechSynthesis.speak(utterance);
});

// Strategy Change listener
strategySelect.addEventListener("change", async () => {
  const formData = new FormData();
  formData.append("strategy", strategySelect.value);
  await fetch("/api/strategy", { method: "POST", body: formData });
});
