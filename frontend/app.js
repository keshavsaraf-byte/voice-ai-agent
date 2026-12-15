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
  vad: null,
  abortController: null,
  audioQueue: [],
  isPlayingAudio: false,
  currentAudio: null,
  playCtx: null,
  nextPlayTime: 0,
  activeSources: [],
  decodeChain: Promise.resolve(),
  playbackGen: 0, // bumped on every stop; queued decode/play work from an older generation is dropped
  pendingDecodes: 0,
  openedTabs: {},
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
  installPwaBtn: $("installPwaBtn"),
  docsBtn: $("docsBtn"),
  docsCount: $("docsCount"),
  drawerBackdrop: $("drawerBackdrop"),
  docsDrawer: $("docsDrawer"),
  closeDocsBtn: $("closeDocsBtn"),
  dropzone: $("dropzone"),
  docFileInput: $("docFileInput"),
  uploadStatus: $("uploadStatus"),
  docList: $("docList"),
  contactsBtn: $("contactsBtn"),
  contactsCount: $("contactsCount"),
  contactsBackdrop: $("contactsBackdrop"),
  contactsDrawer: $("contactsDrawer"),
  closeContactsBtn: $("closeContactsBtn"),
  importContactsBtn: $("importContactsBtn"),
  contactForm: $("contactForm"),
  contactNameInput: $("contactNameInput"),
  contactPhoneInput: $("contactPhoneInput"),
  contactStatus: $("contactStatus"),
  contactList: $("contactList"),
};

function setOrbState(mode, label) {
  el.voiceOrb.classList.remove("recording", "thinking", "speaking");
  if (mode) el.voiceOrb.classList.add(mode);
  if (label) el.statusLabel.textContent = label;
  if (mode !== "recording") {
    el.orbRing.style.transform = "scale(1)";
  }
}

// The Stop button is visible whenever the assistant is thinking or speaking.
function updateStopButton() {
  el.stopAudioBtn.classList.toggle("hidden", !(state.isBusy || state.isPlayingAudio));
}

function stopAudioPlayback() {
  state.playbackGen += 1;
  state.audioQueue.forEach((item) => URL.revokeObjectURL(item.url));
  state.audioQueue = [];
  if (state.currentAudio) {
    const audio = state.currentAudio;
    state.currentAudio = null; // cleared first so its onended/onerror can't start the next clip
    audio.onended = null;
    audio.onerror = null;
    audio.pause();
  }
  state.activeSources.forEach((src) => {
    src.onended = null;
    try { src.stop(); } catch {}
  });
  state.activeSources = [];
  state.nextPlayTime = 0;
  state.pendingDecodes = 0;
  state.decodeChain = Promise.resolve();
  state.isPlayingAudio = false;
  updateStopButton();
  if (!state.isRecording && !state.isBusy) {
    setOrbState("", "Tap the orb or press Space to speak");
  }
}

// Tell the server to stop generating text and speech for this session; dropping the connection
// alone does not interrupt the model or the speech synthesis that is already running there.
function cancelServerWork(requestId) {
  if (!requestId) return;
  fetch("/api/session/cancel", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: state.sessionId, request_id: requestId }),
    keepalive: true,
  }).catch(() => {});
}

// Stop button / Escape: silence audio AND cancel the in-flight request so the model stops
// generating and no further audio chunks arrive, then wait for the next query.
function stopEverything() {
  const controller = state.abortController;
  if (controller) {
    controller.stoppedByUser = true;
    state.abortController = null; // the aborted request must not reset the UI after us
    controller.abort();
    cancelServerWork(controller.requestId);
  }
  stopAudioPlayback();
  state.isBusy = false;
  el.sendBtn.disabled = false;
  updateStopButton();
  if (!state.isRecording) {
    setOrbState("", "Stopped — tap the orb or type to ask again");
  }
}

function base64ToUint8Array(b64) {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes;
}

function base64ToBlobUrl(b64, mime = "audio/wav") {
  const bytes = base64ToUint8Array(b64);
  return URL.createObjectURL(new Blob([bytes], { type: mime }));
}

function getPlaybackContext() {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) return null;
  if (!state.playCtx || state.playCtx.state === "closed") {
    state.playCtx = new AudioCtx();
  }
  if (state.playCtx.state === "suspended") {
    state.playCtx.resume().catch(() => {});
  }
  return state.playCtx;
}

function enqueueAudioBase64(b64) {
  if (!b64) return;
  const ctx = getPlaybackContext();
  if (!ctx) {
    const url = base64ToBlobUrl(b64);
    state.audioQueue.push({ url });
    if (!state.isPlayingAudio) {
      playNextAudio();
    }
    return;
  }

  const gen = state.playbackGen;
  state.isPlayingAudio = true;
  state.pendingDecodes += 1;
  updateStopButton();
  setOrbState("speaking", "Speaking...");

  const bytes = base64ToUint8Array(b64);
  state.decodeChain = state.decodeChain
    .then(async () => {
      if (gen !== state.playbackGen) return; // stopped while queued
      const audioBuf = await ctx.decodeAudioData(bytes.buffer.slice(0));
      if (gen !== state.playbackGen) return; // stopped while decoding

      const src = ctx.createBufferSource();
      src.buffer = audioBuf;
      src.connect(ctx.destination);

      const now = ctx.currentTime;
      const startAt = Math.max(now + 0.02, state.nextPlayTime);
      state.nextPlayTime = startAt + audioBuf.duration;

      state.activeSources.push(src);
      src.onended = () => {
        if (gen !== state.playbackGen) return;
        state.activeSources = state.activeSources.filter((s) => s !== src);
        // Only go idle when nothing is playing and no later chunk is still being decoded.
        if (state.activeSources.length === 0 && state.pendingDecodes === 0) {
          state.isPlayingAudio = false;
          state.nextPlayTime = 0;
          updateStopButton();
          if (!state.isRecording && !state.isBusy) {
            setOrbState("", "Tap the orb or press Space to speak");
          }
        }
      };
      src.start(startAt);
      state.pendingDecodes = Math.max(0, state.pendingDecodes - 1);
    })
    .catch(() => {
      if (gen !== state.playbackGen) return;
      state.pendingDecodes = Math.max(0, state.pendingDecodes - 1);
      // Fallback to HTML5 Audio if decodeAudioData fails on a chunk
      const url = base64ToBlobUrl(b64);
      state.audioQueue.push({ url });
      if (!state.currentAudio) {
        playNextAudio();
      }
    });
}

function playNextAudio() {
  if (state.audioQueue.length === 0) {
    state.isPlayingAudio = false;
    state.currentAudio = null;
    updateStopButton();
    if (!state.isRecording && !state.isBusy) {
      setOrbState("", "Tap the orb or press Space to speak");
    }
    return;
  }

  const next = state.audioQueue.shift();
  const audio = new Audio(next.url);
  state.currentAudio = audio;
  state.isPlayingAudio = true;
  updateStopButton();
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
    if (state.currentAudio !== audio) return; // stopped by the user, not blocked by the browser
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

function executePwaAction(act) {
  if (!act || !act.action) return;
  if (act.action === "MAKE_CALL" && act.url) {
    window.location.href = act.url;
    return;
  }
  if ((act.action === "SEND_WHATSAPP" || act.action === "OPEN_APP") && act.url) {
    const win = window.open(act.url, "_blank", "noopener");
    if (!win) {
      // Fallback if the mobile browser blocked an async popup
      window.location.href = act.url;
    } else if (act.action === "OPEN_APP" && act.data?.key) {
      state.openedTabs[act.data.key] = win;
    }
    return;
  }
  if (act.action === "CLOSE_APP") {
    const key = (act.data?.key || "").toLowerCase();
    const matchKey = Object.keys(state.openedTabs).find(
      (k) => k === key || k.includes(key) || key.includes(k)
    );
    if (matchKey) {
      const w = state.openedTabs[matchKey];
      try {
        if (w && !w.closed) w.close();
      } catch {}
      delete state.openedTabs[matchKey];
    }
  }
}

function addAssistantMeta(container, { tools = [], timings = null, audioChunks = [], actions = [] }) {
  const meta = document.createElement("div");
  meta.className = "msg-meta";

  tools.forEach((t) => {
    const pill = document.createElement("span");
    pill.className = "tool-pill";
    pill.textContent = t;
    meta.appendChild(pill);
  });

  actions.forEach((act) => {
    if (!act.url) return;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "action-btn";
    btn.textContent = act.label || act.action;
    btn.onclick = () => executePwaAction(act);
    meta.appendChild(btn);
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
  const controller = new AbortController();
  controller.requestId = crypto.randomUUID ? crypto.randomUUID() : `req_${Date.now()}_${Math.random()}`;
  state.abortController = controller;
  state.isBusy = true;
  el.sendBtn.disabled = true;
  updateStopButton();
  setOrbState("thinking", "Thinking...");

  let userMsg = userBubble;
  let assistantMsg = null;
  let assistantText = "";
  const audioChunks = [];
  const pwaActions = [];

  try {
    const resp = await fetch(url, {
      ...fetchOptions,
      headers: { ...(fetchOptions.headers || {}), "X-Request-Id": controller.requestId },
      signal: controller.signal,
    });
    if (!resp.ok) {
      const errText = await resp.text();
      throw new Error(errText || `HTTP ${resp.status}`);
    }

    await consumeNdjsonStream(resp, (ev) => {
      if (controller.signal.aborted) return; // stopped: drop anything still in flight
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
      } else if (ev.event === "action") {
        pwaActions.push(ev);
        executePwaAction(ev);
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
          actions: pwaActions,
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
    if (controller.stoppedByUser && assistantMsg) {
      const note = document.createElement("div");
      note.className = "msg-meta";
      note.textContent = "Stopped";
      assistantMsg.container.appendChild(note);
    }
    // Only the request that still owns the UI may reset it; an aborted older request must not
    // clear the busy state or abort controller of the one that replaced it.
    if (state.abortController === controller) {
      state.abortController = null;
      state.isBusy = false;
      el.sendBtn.disabled = false;
      updateStopButton();
      if (!state.isPlayingAudio && !state.isRecording) {
        setOrbState("", "Tap the orb or press Space to speak");
      }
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

  let peak = 0;
  for (let i = 0; i < samples.length; i++) {
    const absVal = Math.abs(samples[i]);
    if (absVal > peak) peak = absVal;
  }
  // Gently normalize quiet microphone recordings so Whisper hears soft speech clearly
  const gain = peak > 0.004 && peak < 0.7 ? Math.min(0.85 / peak, 10.0) : 1.0;

  let byteOffset = 44;
  for (let i = 0; i < samples.length; i++) {
    const clamped = Math.max(-1, Math.min(1, samples[i] * gain));
    view.setInt16(byteOffset, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
    byteOffset += 2;
  }
  return new Blob([buffer], { type: "audio/wav" });
}

// --- Voice activity detection (auto-stop) tuning ---------------------------------------------
const VAD = {
  frameSize: 2048,        // ScriptProcessor buffer (~43ms @48k) -> finer decisions than 4096
  calibrateMs: 300,       // measure ambient noise at the start
  floorMax: 0.025,        // never let calibration push the speech threshold above ~0.06
  minThreshold: 0.015,
  thresholdRatio: 2.5,
  minSpeechMs: 160,       // speech must last this long (ignores clicks / taps / coughs)
  silenceMs: 750,         // end-of-speech pause that triggers auto-stop
  noSpeechTimeoutMs: 8000,// nothing said -> give up, don't hang forever
  maxRecordMs: 30000,     // hard cap
  prerollMs: 300,         // audio kept before first speech
  tailMs: 250,            // audio kept after last speech (rest of the silence is trimmed)
};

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

  const processor = ctx.createScriptProcessor(VAD.frameSize, 1, 1);
  const silentGain = ctx.createGain();
  silentGain.gain.value = 0;
  source.connect(processor);
  processor.connect(silentGain);
  silentGain.connect(ctx.destination);

  state.pcmChunks = [];
  const vad = {
    startedAt: performance.now(),
    noiseSum: 0,
    noiseFrames: 0,
    noiseFloor: 0.008,
    speechMs: 0,
    heardSpeech: false,
    lastLoudAt: 0,
    firstLoudChunk: -1,
    lastLoudChunk: -1,
    frameMs: (VAD.frameSize / ctx.sampleRate) * 1000,
    done: false,
  };
  state.vad = vad;

  // Driven by the audio callback, NOT requestAnimationFrame: rAF is paused when the tab is
  // hidden / the phone screen dims, which used to make auto-stop silently never fire.
  processor.onaudioprocess = (e) => {
    if (!state.isRecording || vad.done) return;
    const input = e.inputBuffer.getChannelData(0);
    state.pcmChunks.push(new Float32Array(input));
    const idx = state.pcmChunks.length - 1;

    let sumSq = 0;
    for (let i = 0; i < input.length; i++) sumSq += input[i] * input[i];
    const rms = Math.sqrt(sumSq / input.length);
    vad.lastRms = rms;

    const now = performance.now();
    const elapsed = now - vad.startedAt;

    if (elapsed < VAD.calibrateMs && !vad.heardSpeech) {
      vad.noiseSum += rms;
      vad.noiseFrames += 1;
      vad.noiseFloor = Math.min(VAD.floorMax, Math.max(0.004, vad.noiseSum / vad.noiseFrames));
    } else if (rms < vad.noiseFloor * 1.35) {
      vad.noiseFloor = Math.min(VAD.floorMax, vad.noiseFloor * 0.95 + rms * 0.05);
    }

    const threshold = Math.max(VAD.minThreshold, vad.noiseFloor * VAD.thresholdRatio);
    if (rms > threshold) {
      vad.speechMs += vad.frameMs;
      vad.lastLoudAt = now;
      if (vad.firstLoudChunk < 0) vad.firstLoudChunk = idx;
      vad.lastLoudChunk = idx;
      if (vad.speechMs >= VAD.minSpeechMs) vad.heardSpeech = true;
    }

    if (!el.autoVadToggle.checked) return;

    let stopReason = null;
    if (vad.heardSpeech && now - vad.lastLoudAt > VAD.silenceMs) stopReason = "silence";
    else if (!vad.heardSpeech && elapsed > VAD.noSpeechTimeoutMs) stopReason = "no-speech";
    else if (elapsed > VAD.maxRecordMs) stopReason = "max";

    if (stopReason) {
      vad.done = true;
      // Leave the audio callback before tearing the graph down.
      setTimeout(() => stopRecording({ discard: stopReason === "no-speech" }), 0);
    }
  };

  state.audioCtx = ctx;
  state.analyser = analyser;
  state.processor = processor;
  state.silentGain = silentGain;

  // rAF is only used for the orb animation now.
  const data = new Uint8Array(analyser.fftSize);
  const tick = () => {
    if (!state.isRecording) return;
    analyser.getByteTimeDomainData(data);
    let sumSq = 0;
    for (let i = 0; i < data.length; i++) {
      const norm = (data[i] - 128) / 128;
      sumSq += norm * norm;
    }
    const rms = Math.sqrt(sumSq / data.length);
    const scale = 1 + Math.min(rms * 6.0, 0.65);
    el.orbRing.style.transform = `scale(${scale.toFixed(3)})`;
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
    cancelServerWork(state.abortController.requestId); // barge-in: don't let the old answer run on
  }

  try {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error(
        "Microphone requires HTTPS or localhost. On mobile over Wi-Fi, serve via HTTPS (e.g. Tailscale/Cloudflare Tunnel) or use adb reverse for localhost."
      );
    }
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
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

async function stopRecording(opts) {
  // Called with a click Event from some paths; only honour an explicit options object.
  const discard = !!(opts && opts.discard === true);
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
  const vad = state.vad;
  let pcmChunks = state.pcmChunks;
  state.pcmChunks = [];
  state.vad = null;
  cleanupMicStream();

  if (discard) {
    setOrbState("", "Didn't hear anything — tap the orb to try again");
    return;
  }

  // Trim leading/trailing silence: less audio to upload and less for Whisper to decode.
  if (vad && vad.firstLoudChunk >= 0) {
    const perChunk = (VAD.frameSize / sampleRate) * 1000;
    const pre = Math.ceil(VAD.prerollMs / perChunk);
    const tail = Math.ceil(VAD.tailMs / perChunk);
    pcmChunks = pcmChunks.slice(
      Math.max(0, vad.firstLoudChunk - pre),
      Math.min(pcmChunks.length, vad.lastLoudChunk + tail + 1)
    );
  }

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

el.stopAudioBtn.onclick = stopEverything;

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
  if (e.code === "Escape" && (state.isBusy || state.isPlayingAudio)) {
    e.preventDefault();
    stopEverything();
    return;
  }
  if (e.code !== "Space") return;
  const tag = document.activeElement?.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA") return;
  e.preventDefault();
  el.voiceOrb.click();
});

el.newChatBtn.onclick = async () => {
  stopEverything();
  if (!state.isRecording) setOrbState("", "Tap the orb or press Space to speak");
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

// Contacts Drawer
function setContactsDrawerOpen(open) {
  el.contactsBackdrop.classList.toggle("hidden", !open);
  el.contactsDrawer.classList.toggle("hidden", !open);
}

el.contactsBtn.onclick = () => {
  setContactsDrawerOpen(true);
  refreshContacts();
};
el.closeContactsBtn.onclick = () => setContactsDrawerOpen(false);
el.contactsBackdrop.onclick = () => setContactsDrawerOpen(false);

async function refreshContacts() {
  try {
    const r = await fetch("/api/contacts");
    const data = await r.json();
    const contacts = data.contacts || [];
    el.contactsCount.textContent = String(contacts.length);
    el.contactList.innerHTML = "";
    if (!contacts.length) {
      el.contactList.innerHTML = '<p class="muted small">No contacts saved yet.</p>';
      return;
    }
    contacts.forEach((c) => {
      const row = document.createElement("div");
      row.className = "doc-item";
      row.innerHTML = `
        <div>
          <div class="doc-name"></div>
          <div class="doc-sub"></div>
        </div>
        <button class="btn-ghost" type="button">Delete</button>
      `;
      row.querySelector(".doc-name").textContent = c.name;
      row.querySelector(".doc-sub").textContent = `${c.phone_number} · ${c.label || "Mobile"}`;
      row.querySelector("button").onclick = async () => {
        await fetch(`/api/contacts/${encodeURIComponent(c.id)}`, { method: "DELETE" });
        refreshContacts();
      };
      el.contactList.appendChild(row);
    });
  } catch {
    el.contactList.innerHTML = '<p class="muted small">Failed to load contacts.</p>';
  }
}

el.contactForm.onsubmit = async (e) => {
  e.preventDefault();
  const name = el.contactNameInput.value.trim();
  const phone = el.contactPhoneInput.value.trim();
  if (!name || !phone) return;
  el.contactStatus.textContent = "Saving...";
  try {
    const r = await fetch("/api/contacts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, phone_number: phone }),
    });
    const d = await r.json();
    if (!r.ok) {
      el.contactStatus.textContent = d.detail || "Failed to save contact.";
      return;
    }
    el.contactNameInput.value = "";
    el.contactPhoneInput.value = "";
    el.contactStatus.textContent = `Saved ${d.contact.name}.`;
    refreshContacts();
  } catch (err) {
    el.contactStatus.textContent = `Error: ${err.message}`;
  }
};

el.importContactsBtn.onclick = async () => {
  if (!("contacts" in navigator && "ContactsManager" in window)) {
    el.contactStatus.textContent = "Phone Contact Picker is supported in Chrome on Android. Add contacts manually below.";
    return;
  }
  try {
    const picked = await navigator.contacts.select(["name", "tel"], { multiple: true });
    const items = [];
    picked.forEach((entry) => {
      const name = (entry.name && entry.name[0]) || "";
      const phones = entry.tel || [];
      phones.forEach((p) => {
        if (name && p) items.push({ name, phone_number: p, label: "Phone" });
      });
    });
    if (!items.length) return;
    const r = await fetch("/api/contacts/import", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ contacts: items }),
    });
    const d = await r.json();
    el.contactStatus.textContent = `Imported ${d.imported || 0} contact(s).`;
    refreshContacts();
  } catch (err) {
    el.contactStatus.textContent = `Import cancelled or failed: ${err.message}`;
  }
};

refreshContacts();

// PWA Service Worker & Install Prompt
if ("serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("/sw.js").catch(() => {});
  });
}

let deferredInstallPrompt = null;
window.addEventListener("beforeinstallprompt", (e) => {
  e.preventDefault();
  deferredInstallPrompt = e;
  if (el.installPwaBtn) {
    el.installPwaBtn.classList.remove("hidden");
  }
});

if (el.installPwaBtn) {
  el.installPwaBtn.onclick = async () => {
    if (!deferredInstallPrompt) return;
    deferredInstallPrompt.prompt();
    try {
      await deferredInstallPrompt.userChoice;
    } finally {
      deferredInstallPrompt = null;
      el.installPwaBtn.classList.add("hidden");
    }
  };
}

window.addEventListener("appinstalled", () => {
  deferredInstallPrompt = null;
  if (el.installPwaBtn) {
    el.installPwaBtn.classList.add("hidden");
  }
});
