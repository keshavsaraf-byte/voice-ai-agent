const $ = (id) => document.getElementById(id);

const state = {
  sessionId: (crypto.randomUUID ? crypto.randomUUID() : `sess_${Date.now()}`),
  isRecording: false,
  isBusy: false,
  recorder: null,
  stream: null,
  chunks: [],
  pcmChunks: [],
  processor: null,
  silentGain: null,
  audioCtx: null,
  analyser: null,
  vadRaf: null,
  abortController: null,
  audioQueue: [],
  isPlayingAudio: false,
  currentAudio: null,
};

const el = {
  healthDot: $("healthDot"),
  healthText: $("healthText"),
  autoVadToggle: $("autoVadToggle"),
  voiceOnlyToggle: $("voiceOnlyToggle"),
  speakTypedToggle: $("speakTypedToggle"),
  stage: $("stage"),
  voiceOrb: $("voiceOrb"),
  orbRing: $("orbRing"),
  statusLabel: $("statusLabel"),
  stopAudioBtn: $("stopAudioBtn"),
  liveCaption: $("liveCaption"),
  messages: $("messages"),
  emptyState: $("emptyState"),
  chatForm: $("chatForm"),
  textInput: $("textInput"),
  sendBtn: $("sendBtn"),
  newChatBtn: $("newChatBtn"),
  docsBtn: $("docsBtn"),
  docsCount: $("docsCount"),
  drawerBackdrop: $("drawerBackdrop"),
  docsDrawer: $("docsDrawer"),
  closeDocsBtn: $("closeDocsBtn"),
  dropzone: $("dropzone"),
  docFileInput: $("docFileInput"),
  uploadStatus: $("uploadStatus"),
  docList: $("docList"),
};

function setOrbState(mode, label) {
  el.voiceOrb.classList.remove("recording", "thinking", "speaking");
  if (mode) el.voiceOrb.classList.add(mode);
  if (label) el.statusLabel.textContent = label;
  if (mode !== "recording") {
    el.orbRing.style.transform = "scale(1)";
  }
}

function stopAudioPlayback() {
  state.audioQueue.forEach((item) => URL.revokeObjectURL(item.url));
  state.audioQueue = [];
  if (state.currentAudio) {
    state.currentAudio.pause();
    state.currentAudio = null;
  }
  state.isPlayingAudio = false;
  el.stopAudioBtn.classList.add("hidden");
  if (!state.isRecording && !state.isBusy) {
    setOrbState("", "Tap the orb or press Space to speak");
  }
}

function base64ToBlobUrl(b64, mime = "audio/wav") {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return URL.createObjectURL(new Blob([bytes], { type: mime }));
}

function enqueueAudioBase64(b64) {
  if (!b64) return;
  const url = base64ToBlobUrl(b64);
  state.audioQueue.push({ url });
  if (!state.isPlayingAudio) {
    playNextAudio();
  }
}

function playNextAudio() {
  if (state.audioQueue.length === 0) {
    state.isPlayingAudio = false;
    state.currentAudio = null;
    el.stopAudioBtn.classList.add("hidden");
    if (!state.isRecording && !state.isBusy) {
      setOrbState("", "Tap the orb or press Space to speak");
    }
    return;
  }

  const next = state.audioQueue.shift();
  const audio = new Audio(next.url);
  state.currentAudio = audio;
  state.isPlayingAudio = true;
  el.stopAudioBtn.classList.remove("hidden");
  setOrbState("speaking", "Speaking...");

  const cleanupAndNext = () => {
    URL.revokeObjectURL(next.url);
    if (state.currentAudio === audio) {
      playNextAudio();
    }
  };
  audio.onended = cleanupAndNext;
  audio.onerror = cleanupAndNext;
  audio.play().catch(() => {
    setOrbState("", "Audio blocked by browser — click Replay on message");
    cleanupAndNext();
  });
}

function appendMessage(role, initialText = "") {
  if (el.emptyState) el.emptyState.classList.add("hidden");
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  const body = document.createElement("div");
  body.className = "msg-body";
  body.textContent = initialText;
  div.appendChild(body);
  el.messages.appendChild(div);
  el.messages.scrollTop = el.messages.scrollHeight;
  return { container: div, body };
}

function addAssistantMeta(container, { tools = [], timings = null, audioChunks = [] }) {
  const meta = document.createElement("div");
  meta.className = "msg-meta";

  tools.forEach((t) => {
    const pill = document.createElement("span");
    pill.className = "tool-pill";
    pill.textContent = t;
    meta.appendChild(pill);
  });

  if (timings) {
    const parts = [];
    if (timings.stt) parts.push(`STT ${timings.stt}ms`);
    if (timings.first_audio) parts.push(`First voice ${timings.first_audio}ms`);
    if (timings.total) parts.push(`Total ${timings.total}ms`);
    if (parts.length) {
      const span = document.createElement("span");
      span.textContent = parts.join(" · ");
      meta.appendChild(span);
    }
  }

  if (audioChunks.length > 0) {
    const replay = document.createElement("button");
    replay.type = "button";
    replay.className = "replay-btn";
    replay.textContent = "Replay voice";
    replay.onclick = () => {
      stopAudioPlayback();
      audioChunks.forEach((b64) => enqueueAudioBase64(b64));
    };
    meta.appendChild(replay);
  }

  if (meta.childNodes.length > 0) {
    container.appendChild(meta);
  }
}

async function consumeNdjsonStream(response, handlers) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() || "";

    for (const line of lines) {
      if (!line.trim()) continue;
      let ev;
      try {
        ev = JSON.parse(line);
      } catch {
        continue;
      }
      handlers(ev);
    }
  }
  if (buffer.trim()) {
    try {
      handlers(JSON.parse(buffer));
    } catch {
      // ignore trailing partial chunk
    }
  }
}

async function runStreamingRequest(url, fetchOptions, { userBubble = null } = {}) {
  stopAudioPlayback();
  if (state.abortController) {
    state.abortController.abort();
  }
  state.abortController = new AbortController();
  state.isBusy = true;
  el.sendBtn.disabled = true;
  setOrbState("thinking", "Thinking...");

  let userMsg = userBubble;
  let assistantMsg = null;
  let assistantText = "";
  const audioChunks = [];

  try {
    const resp = await fetch(url, { ...fetchOptions, signal: state.abortController.signal });
    if (!resp.ok) {
      const errText = await resp.text();
      throw new Error(errText || `HTTP ${resp.status}`);
    }

    await consumeNdjsonStream(resp, (ev) => {
      if (ev.event === "transcript") {
        if (!userMsg) {
          userMsg = appendMessage("user", ev.text);
        } else {
          userMsg.body.textContent = ev.text;
        }
        el.liveCaption.textContent = `You: "${ev.text}"`;
        el.liveCaption.classList.remove("hidden");
      } else if (ev.event === "tool") {
        setOrbState("thinking", `Using ${ev.name}...`);
      } else if (ev.event === "token") {
        if (!assistantMsg) {
          assistantMsg = appendMessage("assistant", "");
        }
        assistantText += ev.text;
        assistantMsg.body.textContent = assistantText;
        if (el.voiceOnlyToggle.checked) {
          el.liveCaption.textContent = assistantText;
          el.liveCaption.classList.remove("hidden");
        }
        el.messages.scrollTop = el.messages.scrollHeight;
      } else if (ev.event === "audio_chunk") {
        audioChunks.push(ev.audio_b64);
        enqueueAudioBase64(ev.audio_b64);
      } else if (ev.event === "done") {
        if (!assistantMsg) {
          assistantMsg = appendMessage("assistant", ev.response || "");
        } else if (ev.response) {
          assistantMsg.body.textContent = ev.response;
        }
        if (el.voiceOnlyToggle.checked && ev.response) {
          el.liveCaption.textContent = ev.response;
          el.liveCaption.classList.remove("hidden");
        }
        addAssistantMeta(assistantMsg.container, {
          tools: ev.tools_used || [],
          timings: ev.timings_ms || null,
          audioChunks,
        });
      } else if (ev.event === "error") {
        appendMessage("error", ev.detail || "Something went wrong.");
      }
    });
  } catch (err) {
    if (err.name !== "AbortError") {
      appendMessage("error", `Request failed: ${err.message}`);
    }
  } finally {
    state.isBusy = false;
    el.sendBtn.disabled = false;
    state.abortController = null;
    if (!state.isPlayingAudio && !state.isRecording) {
      setOrbState("", "Tap the orb or press Space to speak");
    }
  }
}

function cleanupMicStream() {
  if (state.vadRaf) {
    cancelAnimationFrame(state.vadRaf);
    state.vadRaf = null;
  }
  if (state.processor) {
    try { state.processor.disconnect(); } catch {}
    state.processor.onaudioprocess = null;
    state.processor = null;
  }
  if (state.silentGain) {
    try { state.silentGain.disconnect(); } catch {}
    state.silentGain = null;
  }
  if (state.audioCtx) {
    state.audioCtx.close().catch(() => {});
    state.audioCtx = null;
    state.analyser = null;
  }
  if (state.stream) {
    state.stream.getTracks().forEach((t) => t.stop());
    state.stream = null;
  }
}

function encodeWav16k(pcmChunks, inputSampleRate) {
  let totalLen = 0;
  for (const c of pcmChunks) totalLen += c.length;
  const merged = new Float32Array(totalLen);
  let offset = 0;
  for (const c of pcmChunks) {
    merged.set(c, offset);
    offset += c.length;
  }

  const targetRate = 16000;
  let samples = merged;
  if (inputSampleRate && inputSampleRate !== targetRate && merged.length > 0) {
    const ratio = inputSampleRate / targetRate;
    const newLen = Math.max(1, Math.round(merged.length / ratio));
    const resampled = new Float32Array(newLen);
    for (let i = 0; i < newLen; i++) {
      const pos = i * ratio;
      const idx = Math.floor(pos);
      const frac = pos - idx;
      const s0 = merged[idx] || 0;
      const s1 = merged[Math.min(idx + 1, merged.length - 1)] || s0;
      resampled[i] = s0 + (s1 - s0) * frac;
    }
    samples = resampled;
  }

  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeStr = (pos, str) => {
    for (let i = 0; i < str.length; i++) view.setUint8(pos + i, str.charCodeAt(i));
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, targetRate, true);
  view.setUint32(28, targetRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, samples.length * 2, true);

  let byteOffset = 44;
  for (let i = 0; i < samples.length; i++) {
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(byteOffset, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
    byteOffset += 2;
  }
  return new Blob([buffer], { type: "audio/wav" });
}

function startMicCaptureAndVad(stream) {
  const AudioContextCls = window.AudioContext || window.webkitAudioContext;
  if (!AudioContextCls) return false;

  const ctx = new AudioContextCls();
  if (ctx.state === "suspended") {
    ctx.resume().catch(() => {});
  }
  const source = ctx.createMediaStreamSource(stream);
  const analyser = ctx.createAnalyser();
  analyser.fftSize = 1024;
  source.connect(analyser);

  const processor = ctx.createScriptProcessor(4096, 1, 1);
  const silentGain = ctx.createGain();
  silentGain.gain.value = 0;
  source.connect(processor);
  processor.connect(silentGain);
  silentGain.connect(ctx.destination);

  state.pcmChunks = [];
  processor.onaudioprocess = (e) => {
    if (!state.isRecording) return;
    state.pcmChunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
  };

  state.audioCtx = ctx;
  state.analyser = analyser;
  state.processor = processor;
  state.silentGain = silentGain;

  const data = new Uint8Array(analyser.fftSize);
  let heardSpeech = false;
  let lastLoudAt = performance.now();
  const startedAt = performance.now();

  const tick = () => {
    if (!state.isRecording) return;
    analyser.getByteTimeDomainData(data);

    let sumSq = 0;
    for (let i = 0; i < data.length; i++) {
      const norm = (data[i] - 128) / 128;
      sumSq += norm * norm;
    }
    const rms = Math.sqrt(sumSq / data.length);
    const scale = 1 + Math.min(rms * 4.5, 0.55);
    el.orbRing.style.transform = `scale(${scale.toFixed(3)})`;

    const now = performance.now();
    if (rms > 0.028) {
      heardSpeech = true;
      lastLoudAt = now;
    }

    if (
      el.autoVadToggle.checked &&
      heardSpeech &&
      now - startedAt > 900 &&
      now - lastLoudAt > 1400
    ) {
      stopRecording();
      return;
    }
    state.vadRaf = requestAnimationFrame(tick);
  };
  state.vadRaf = requestAnimationFrame(tick);
  return true;
}

async function uploadRecordedAudio(blob, filename) {
  if (!blob || blob.size < 1600) {
    setOrbState("", "Recording was too short — try again");
    return;
  }
  const fd = new FormData();
  fd.append("file", blob, filename);
  fd.append("session_id", state.sessionId);
  fd.append("speak", "true");
  setOrbState("thinking", "Transcribing...");
  await runStreamingRequest("/api/voice/stream", { method: "POST", body: fd });
}

async function startRecording() {
  if (state.isRecording) return;
  stopAudioPlayback();
  if (state.abortController) {
    state.abortController.abort();
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    state.stream = stream;
    state.chunks = [];
    state.recorder = null;
    state.isRecording = true;

    const usingWebAudio = startMicCaptureAndVad(stream);
    if (!usingWebAudio) {
      const recorder = new MediaRecorder(stream);
      state.recorder = recorder;
      recorder.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) state.chunks.push(e.data);
      };
      recorder.onstop = async () => {
        const mimeType = recorder.mimeType || "audio/webm";
        const ext = mimeType.includes("mp4") ? "mp4" : mimeType.includes("ogg") ? "ogg" : "webm";
        const blob = new Blob(state.chunks, { type: mimeType });
        cleanupMicStream();
        state.isRecording = false;
        await uploadRecordedAudio(blob, `recording.${ext}`);
      };
      recorder.start();
    }

    setOrbState("recording", el.autoVadToggle.checked ? "Listening (auto-stop on pause)..." : "Listening — tap to stop");
  } catch (err) {
    cleanupMicStream();
    state.isRecording = false;
    setOrbState("", "Microphone access denied");
    appendMessage("error", `Microphone error: ${err.message}`);
  }
}

async function stopRecording() {
  if (!state.isRecording) return;
  if (state.recorder) {
    if (state.recorder.state !== "inactive") {
      state.recorder.stop();
    } else {
      cleanupMicStream();
      state.isRecording = false;
    }
    return;
  }

  state.isRecording = false;
  const sampleRate = state.audioCtx ? state.audioCtx.sampleRate : 16000;
  const pcmChunks = state.pcmChunks;
  state.pcmChunks = [];
  cleanupMicStream();

  const wavBlob = encodeWav16k(pcmChunks, sampleRate);
  await uploadRecordedAudio(wavBlob, "recording.wav");
}

el.voiceOrb.onclick = () => {
  if (state.isRecording) {
    stopRecording();
  } else {
    startRecording();
  }
};

el.stopAudioBtn.onclick = stopAudioPlayback;

el.voiceOnlyToggle.onchange = () => {
  el.stage.classList.toggle("voice-only", el.voiceOnlyToggle.checked);
};

el.chatForm.onsubmit = async (e) => {
  e.preventDefault();
  const msg = el.textInput.value.trim();
  if (!msg || state.isBusy) return;
  el.textInput.value = "";
  const userMsg = appendMessage("user", msg);
  await runStreamingRequest(
    "/api/chat/stream",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: msg,
        session_id: state.sessionId,
        speak: el.speakTypedToggle.checked,
      }),
    },
    { userBubble: userMsg }
  );
};

document.querySelectorAll(".chip").forEach((btn) => {
  btn.onclick = () => {
    el.textInput.value = btn.dataset.prompt || "";
    el.chatForm.requestSubmit();
  };
});

window.addEventListener("keydown", (e) => {
  if (e.code !== "Space") return;
  const tag = document.activeElement?.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA") return;
  e.preventDefault();
  el.voiceOrb.click();
});

el.newChatBtn.onclick = async () => {
  stopAudioPlayback();
  try {
    await fetch("/api/session/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: state.sessionId }),
    });
  } catch {
    // ignore reset network errors
  }
  state.sessionId = crypto.randomUUID ? crypto.randomUUID() : `sess_${Date.now()}`;
  el.messages.innerHTML = "";
  if (el.emptyState) {
    el.emptyState.classList.remove("hidden");
    el.messages.appendChild(el.emptyState);
  }
  el.liveCaption.classList.add("hidden");
  el.liveCaption.textContent = "";
};

function setDrawerOpen(open) {
  el.drawerBackdrop.classList.toggle("hidden", !open);
  el.docsDrawer.classList.toggle("hidden", !open);
}

el.docsBtn.onclick = () => {
  setDrawerOpen(true);
  refreshDocuments();
};
el.closeDocsBtn.onclick = () => setDrawerOpen(false);
el.drawerBackdrop.onclick = () => setDrawerOpen(false);

async function refreshDocuments() {
  try {
    const r = await fetch("/api/rag/documents");
    const data = await r.json();
    const docs = data.documents || [];
    el.docsCount.textContent = String(docs.length);
    el.docList.innerHTML = "";
    if (!docs.length) {
      el.docList.innerHTML = '<p class="muted small">No documents indexed yet.</p>';
      return;
    }
    docs.forEach((doc) => {
      const row = document.createElement("div");
      row.className = "doc-item";
      row.innerHTML = `
        <div>
          <div class="doc-name"></div>
          <div class="doc-sub">${doc.chunks} chunks</div>
        </div>
        <button class="btn-ghost" type="button">Delete</button>
      `;
      row.querySelector(".doc-name").textContent = doc.filename;
      row.querySelector("button").onclick = async () => {
        await fetch(`/api/rag/documents/${encodeURIComponent(doc.doc_id)}`, { method: "DELETE" });
        refreshDocuments();
      };
      el.docList.appendChild(row);
    });
  } catch {
    el.docList.innerHTML = '<p class="muted small">Failed to load documents.</p>';
  }
}

async function uploadDocumentFile(file) {
  if (!file) return;
  const fd = new FormData();
  fd.append("file", file);
  el.uploadStatus.textContent = `Indexing ${file.name}...`;
  try {
    const r = await fetch("/api/rag/ingest", { method: "POST", body: fd });
    const d = await r.json();
    if (!r.ok) {
      el.uploadStatus.textContent = d.detail || "Upload failed.";
      return;
    }
    el.uploadStatus.textContent = d.duplicate
      ? `${d.filename} is already indexed (${d.chunks_indexed} chunks).`
      : `Indexed ${d.chunks_indexed} chunks from ${d.filename}.`;
    refreshDocuments();
  } catch (err) {
    el.uploadStatus.textContent = `Upload error: ${err.message}`;
  }
}

el.docFileInput.onchange = () => {
  if (el.docFileInput.files[0]) {
    uploadDocumentFile(el.docFileInput.files[0]);
    el.docFileInput.value = "";
  }
};

el.dropzone.ondragover = (e) => {
  e.preventDefault();
  el.dropzone.classList.add("dragover");
};
el.dropzone.ondragleave = () => el.dropzone.classList.remove("dragover");
el.dropzone.ondrop = (e) => {
  e.preventDefault();
  el.dropzone.classList.remove("dragover");
  if (e.dataTransfer.files[0]) uploadDocumentFile(e.dataTransfer.files[0]);
};

async function refreshHealth() {
  try {
    const r = await fetch("/api/health");
    const d = await r.json();
    el.docsCount.textContent = String(d.documents_indexed ?? 0);
    const llm = d.llm || d.ollama || {};
    if (llm.reachable && llm.model_ready) {
      el.healthDot.className = "brand-dot ok";
      const label = llm.provider && llm.provider !== "ollama" ? `${llm.provider} · ${llm.model}` : llm.model;
      el.healthText.textContent = `Ready · ${label} · Whisper ${d.whisper_model}`;
    } else if (llm.provider === "ollama" && llm.reachable) {
      el.healthDot.className = "brand-dot";
      el.healthText.textContent = `Ollama running, pull model: ollama pull ${llm.model}`;
    } else if (llm.error) {
      el.healthDot.className = "brand-dot err";
      el.healthText.textContent =
        llm.provider === "ollama"
          ? "Ollama unreachable — start Ollama or set GROQ_API_KEY in .env"
          : `LLM error: ${llm.error}`;
    } else {
      el.healthDot.className = "brand-dot err";
      el.healthText.textContent = "LLM not ready";
    }
  } catch {
    el.healthDot.className = "brand-dot err";
    el.healthText.textContent = "Backend unreachable";
  }
}

refreshHealth();
