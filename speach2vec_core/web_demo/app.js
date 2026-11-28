const byId = (id) => document.getElementById(id);
const mic = byId("mic");
const audioFile = byId("audio-file");
const classifyFile = byId("classify-file");
const playback = byId("playback");
const status = byId("status");
const badge = byId("badge");
const waveform = byId("waveform");
const feature = byId("feature");
const names = {
  neutral: "中性", angry: "愤怒", happy: "高兴", sad: "悲伤", worried: "担忧",
  surprise: "惊讶", surprised: "惊讶", disgusted: "厌恶", disgust: "厌恶",
  fearful: "恐惧", fear: "恐惧", other: "其他", unknown: "未知", "<unk>": "未知",
};
const labelName = (label) => Object.hasOwn(names, label) ? names[label] : label;
const skippedWindows = {
  quiet: {
    result: "音量过低",
    mic: "请靠近麦克风说话，页面会继续检测。",
    file: "所选片段音量过低，请选择音量更高的录音。",
  },
  no_speech: {
    result: "有效语音不足",
    mic: "请说一段完整的话，页面会继续检测。",
    file: "所选片段的有效语音时长不足，请选择开头含有清晰讲话的录音。",
  },
};
const littleEndian = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;
const canRecord = window.isSecureContext && Boolean(navigator.mediaDevices?.getUserMedia && window.AudioWorkletNode);
const fileSampleRate = 16000;
const energyFrameRate = 50;
const energyFloor = -60;
let metadata;
let session;
let latest;
let playbackUrl;
const scores = new Map();

function state(text, kind, detail) {
  badge.textContent = text;
  badge.dataset.state = kind;
  if (status.textContent !== detail) status.textContent = detail;
}

function setupScores(classes) {
  for (const label of classes) {
    const item = document.createElement("li");
    const name = document.createElement("span");
    const value = document.createElement("output");
    const bar = document.createElement("span");
    const fill = document.createElement("i");
    name.textContent = labelName(label);
    value.textContent = "—";
    bar.className = "bar";
    bar.setAttribute("aria-hidden", "true");
    bar.append(fill);
    item.append(name, value, bar);
    byId("scores").append(item);
    scores.set(label, { value, fill });
  }
}

function chart(canvas, duration, evidence = null) {
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.round(canvas.clientWidth * ratio));
  canvas.height = Math.max(1, Math.round(canvas.clientHeight * ratio));
  const { width, height } = canvas;
  const ctx = canvas.getContext("2d");
  if (evidence && duration) {
    ctx.fillStyle = "rgba(241, 189, 132, .22)";
    const start = Math.max(0, evidence.start_sec / duration) * width;
    const end = Math.min(1, evidence.end_sec / duration) * width;
    ctx.fillRect(start, 0, end - start, height);
  }
  ctx.strokeStyle = "#2e443d";
  ctx.lineWidth = ratio;
  ctx.beginPath();
  for (let i = 1; i < 8; i++) {
    const x = width * i / 8;
    ctx.moveTo(x, 0);
    ctx.lineTo(x, height);
  }
  ctx.moveTo(0, height / 2);
  ctx.lineTo(width, height / 2);
  ctx.stroke();
  ctx.strokeStyle = "#a8e7c5";
  ctx.beginPath();
  return ctx;
}

function draw() {
  const duration = latest ? latest.audio.length / latest.rate : 0;
  const wave = chart(waveform, duration);
  const curve = chart(feature, duration, latest?.data.evidence);
  if (!latest) return;

  const { audio, data } = latest;
  const count = Math.min(audio.length, waveform.width);
  const midpoint = waveform.height / 2;
  for (let column = 0; column < count; column++) {
    const start = Math.floor(column * audio.length / count);
    const end = Math.floor((column + 1) * audio.length / count);
    let low = audio[start], high = low;
    for (let i = start + 1; i < end; i++) {
      low = Math.min(low, audio[i]);
      high = Math.max(high, audio[i]);
    }
    const x = column * waveform.width / count;
    wave.moveTo(x, midpoint - high * midpoint);
    wave.lineTo(x, midpoint - low * midpoint);
  }
  wave.stroke();

  if (metadata?.source === "official") {
    drawEnergy(curve, audio, latest.rate);
  } else if (data.attention?.length) {
    const peak = Math.max(...data.attention, Number.EPSILON);
    data.attention.forEach((value, i) => {
      const x = (i + .5) / data.frame_rate_hz / duration * feature.width;
      const y = feature.height * (.92 - .84 * value / peak);
      if (i === 0) curve.moveTo(x, y);
      else curve.lineTo(x, y);
    });
    curve.stroke();
  }
}

function drawEnergy(curve, audio, rate) {
  const frameSize = Math.round(rate / energyFrameRate);
  for (let start = 0; start < audio.length; start += frameSize) {
    const end = Math.min(start + frameSize, audio.length);
    let squares = 0;
    for (let i = start; i < end; i++) squares += audio[i] ** 2;
    const dbfs = Math.max(energyFloor, 10 * Math.log10(squares / (end - start)));
    const x = (start + end) / 2 / audio.length * feature.width;
    const y = feature.height * (.08 + .84 * dbfs / energyFloor);
    if (start === 0) curve.moveTo(x, y);
    else curve.lineTo(x, y);
  }
  curve.stroke();
}

function render(audio, rate, data, skipped) {
  latest = { audio, rate, data };
  byId("result").textContent = skipped
    ? skipped.result
    : data.labels.map(labelName).join("、") || "无类别达到阈值";
  for (const [label, row] of scores) {
    const probability = skipped ? undefined : data.probabilities?.[label];
    row.value.textContent = probability === undefined ? "—" : (probability * 100).toFixed(1) + "%";
    row.fill.style.width = ((probability || 0) * 100) + "%";
  }
  byId("latency").textContent = data.inference_ms === undefined ? "—" : "推理 " + data.inference_ms + " ms";
  if (metadata.source !== "official") {
    byId("feature-detail").textContent = data.evidence
      ? data.evidence.start_sec.toFixed(2) + "–" + data.evidence.end_sec.toFixed(2) + " s"
      : "—";
  }
  byId("duration").textContent = (audio.length / rate).toFixed(2) + " s";
  draw();
}

function requestBody(samples) {
  if (littleEndian) return samples;
  const bytes = new DataView(new ArrayBuffer(samples.byteLength));
  samples.forEach((value, i) => bytes.setFloat32(i * 4, value, true));
  return bytes;
}

async function classify(active, audio) {
  const controller = new AbortController();
  active.request = controller;
  const live = active.kind === "mic";
  const timeout = setTimeout(() => controller.abort(), live ? 15000 : 30000);
  try {
    const response = await fetch("/api/predict?sample_rate=" + active.rate, {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: requestBody(audio),
      signal: controller.signal,
    });
    if (session !== active) return;
    if (response.status === 429) {
      state("模型忙碌", "idle", live ? "将在下一窗口重试。" : "模型正在处理上一段音频，请稍后再点识别音频。");
      return;
    }
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "推理请求失败。");
    if (session !== active) return;
    const skipped = skippedWindows[data.status];
    if (skipped) {
      state(live ? "等待语音" : "未识别", live ? "live" : "idle", skipped[active.kind]);
    } else {
      state(live ? "识别中" : "识别完成", live ? "live" : "idle", active.description);
    }
    render(audio, active.rate, data, skipped);
  } catch (error) {
    if (session === active) {
      const timeoutMessage = live ? "推理超时，将在下一窗口重试。" : "推理超时，请重试。";
      state("请求失败", "error", error.name === "AbortError" ? timeoutMessage : error.message);
    }
  } finally {
    clearTimeout(timeout);
    active.request = null;
  }
}

function acceptSamples(active, chunk) {
  if (session !== active) return;
  const { ring } = active;
  for (const sample of chunk) {
    ring[active.position] = sample;
    active.position = (active.position + 1) % ring.length;
  }
  active.total += chunk.length;
  if (active.total < ring.length || active.total - active.last < active.hop || active.request) return;
  const audio = new Float32Array(ring.length);
  audio.set(ring.subarray(active.position));
  audio.set(ring.subarray(0, active.position), ring.length - active.position);
  active.last = active.total;
  void classify(active, audio);
}

function closeSession() {
  const active = session;
  session = null;
  active?.request?.abort();
  active?.stream?.getTracks().forEach((track) => track.stop());
  if (active?.ctx && active.ctx.state !== "closed") void active.ctx.close().catch(() => {});
  updateControls();
}

function updateControls() {
  const recording = session?.kind === "mic";
  mic.textContent = recording ? "停止麦克风识别" : "开始麦克风识别";
  mic.setAttribute("aria-pressed", String(recording));
  mic.disabled = !metadata || !canRecord;
  audioFile.disabled = !metadata || !window.OfflineAudioContext;
  classifyFile.disabled = audioFile.disabled || !audioFile.files.length || session?.kind === "file";
}

function clearResult() {
  latest = null;
  byId("result").textContent = "—";
  byId("latency").textContent = "—";
  if (metadata.source !== "official") byId("feature-detail").textContent = "—";
  byId("duration").textContent = "—";
  for (const row of scores.values()) {
    row.value.textContent = "—";
    row.fill.style.width = "0";
  }
  draw();
}

async function start() {
  closeSession();
  playback.pause();
  clearResult();
  const active = { kind: "mic", request: null };
  session = active;
  updateControls();
  state("等待麦克风", "idle", "请允许浏览器使用麦克风。");
  try {
    active.ctx = new AudioContext();
    await active.ctx.resume();
    if (session !== active) return;
    active.stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, autoGainControl: false, noiseSuppression: false, echoCancellation: false },
    });
    if (session !== active) {
      active.stream.getTracks().forEach((track) => track.stop());
      return;
    }
    active.rate = active.ctx.sampleRate;
    active.ring = new Float32Array(Math.round(active.rate * metadata.window_sec));
    active.hop = Math.round(active.rate * metadata.interval_sec);
    active.position = active.total = active.last = 0;
    active.description = "使用最近 " + metadata.window_sec + " 秒语音，约每 " + metadata.interval_sec + " 秒更新。";
    await active.ctx.audioWorklet.addModule("/assets/capture.js");
    if (session !== active) return;
    const source = active.ctx.createMediaStreamSource(active.stream);
    const capture = new AudioWorkletNode(active.ctx, "microphone-capture", { channelCount: 1 });
    capture.port.onmessage = (event) => acceptSamples(active, event.data);
    const mute = active.ctx.createGain();
    mute.gain.value = 0;
    source.connect(capture).connect(mute).connect(active.ctx.destination);
    active.stream.getAudioTracks()[0].onended = () => {
      if (session === active) {
        closeSession();
        state("麦克风不可用", "error", "麦克风连接已断开。");
      }
    };
    state("识别中", "live", "正在收集首段 " + metadata.window_sec + " 秒语音。");
  } catch (error) {
    if (session !== active) return;
    closeSession();
    const detail = error.name === "NotAllowedError" ? "请在浏览器站点设置中允许麦克风权限。" : error.message;
    state("麦克风不可用", "error", detail);
  }
}

function selectFile() {
  if (session?.kind === "file") {
    closeSession();
    state("模型就绪", "idle", "请选择要识别的音频。");
  }
  if (playbackUrl) URL.revokeObjectURL(playbackUrl);
  const file = audioFile.files[0];
  playbackUrl = file ? URL.createObjectURL(file) : null;
  playback.hidden = !file;
  if (playbackUrl) playback.src = playbackUrl;
  else playback.removeAttribute("src");
  updateControls();
}

async function decodeFile(file) {
  const decoder = new OfflineAudioContext(1, 1, fileSampleRate);
  const buffer = await decoder.decodeAudioData(await file.arrayBuffer());
  const length = Math.min(buffer.length, Math.round(metadata.window_sec * buffer.sampleRate));
  const audio = new Float32Array(length);
  for (let channel = 0; channel < buffer.numberOfChannels; channel++) {
    const samples = buffer.getChannelData(channel);
    for (let i = 0; i < length; i++) audio[i] += samples[i] / buffer.numberOfChannels;
  }
  return { audio: audio.map((value) => Math.max(-1, Math.min(1, value))), rate: buffer.sampleRate };
}

async function analyzeFile() {
  const file = audioFile.files[0];
  if (!file) return;
  closeSession();
  clearResult();
  const active = { kind: "file", request: null };
  session = active;
  updateControls();
  state("读取音频", "idle", file.name);
  try {
    const { audio, rate } = await decodeFile(file);
    if (session !== active) return;
    if (audio.length < Math.round(metadata.min_window_sec * rate)) {
      state("音频过短", "error", "至少需要 " + metadata.min_window_sec + " 秒音频。");
      return;
    }
    active.rate = rate;
    active.description = file.name + " · 开头 " + (audio.length / rate).toFixed(2) + " 秒";
    state("识别中", "live", active.description);
    await classify(active, audio);
  } catch {
    if (session === active) state("无法读取音频", "error", "请尝试当前浏览器支持的格式，例如 WAV 或 MP3。");
  } finally {
    if (session === active) closeSession();
  }
}

mic.addEventListener("click", () => {
  if (session?.kind === "mic") {
    closeSession();
    state("已暂停", "idle", "麦克风已关闭。");
  } else void start();
});
audioFile.addEventListener("change", selectFile);
classifyFile.addEventListener("click", () => void analyzeFile());
window.addEventListener("pagehide", () => {
  if (session) closeSession();
});
new ResizeObserver(draw).observe(waveform);

async function initialize() {
  try {
    const response = await fetch("/api/model");
    if (!response.ok) throw new Error("无法读取模型信息。");
    metadata = await response.json();
    const official = metadata.source === "official";
    const modelVersion = official ? "官方预训练" : "微调 · epoch " + metadata.epoch;
    byId("model").textContent = metadata.model + " · " + modelVersion + " · " + metadata.device;
    byId("feature-title").textContent = official ? "短时能量" : "帧级注意力";
    byId("feature-detail").textContent = official ? "−60 至 0 dBFS" : "—";
    byId("feature-hint").textContent = official
      ? "每 20 ms 计算语音的均方根电平。"
      : "高亮区间用于定位核听线索，时间从当前音频片段起点计。";
    setupScores(metadata.classes);
    updateControls();
    const uploadHint = byId("upload-hint");
    uploadHint.textContent = "播放器播放整段音频，推理取开头至多 " + metadata.window_sec + " 秒。";
    uploadHint.hidden = audioFile.disabled;
    const detail = canRecord ? "使用麦克风实时识别，或选择音频文件。"
      : "麦克风需要支持音频采集的浏览器和 localhost 或 HTTPS。";
    state("模型就绪", "idle", detail);
  } catch (error) {
    state("连接失败", "error", error.message);
  }
}
void initialize();
