"use strict";
const byId = id => document.getElementById(id);
const record = byId("record");
const hint = byId("hint");
const player = byId("playback");
const canvas = document.querySelector("canvas");
const labels = ["angry", "disgusted", "fearful", "happy", "neutral", "sad", "surprised"];
const title = value => value[0].toUpperCase() + value.slice(1);
let capture = null;
let previewUrl = null;
let sessionVersion = 0;
let pending = null;
let peaks = new Float32Array(160);

function showScores(scores) {
  const ordered = scores ? [...labels].sort((a, b) => scores[b] - scores[a]) : labels;
  byId("prediction").textContent = scores ? title(ordered[0]) : "Awaiting recording";
  byId("scores").replaceChildren(...ordered.map((label, index) => {
    const row = document.createElement("div");
    row.className = scores && index === 0 ? "score winner" : "score";
    const name = document.createElement("span");
    name.textContent = title(label);
    const track = document.createElement("span");
    track.className = "track";
    const fill = document.createElement("span");
    fill.className = "fill";
    track.append(fill);
    const value = document.createElement("span");
    value.className = "value";
    value.textContent = scores ? (100 * scores[label]).toFixed(1) + "%" : "—";
    fill.style.width = (scores ? scores[label] * 100 : 0) + "%";
    row.append(name, track, value);
    return row;
  }));
}

function draw() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.round(w * scale);
  canvas.height = Math.round(h * scale);
  const ctx = canvas.getContext("2d");
  ctx.scale(scale, scale);
  ctx.strokeStyle = "#ffffff18";
  ctx.beginPath();
  for (let i = 0; i <= 20; i++) {
    ctx.moveTo(w * i / 20, 8);
    ctx.lineTo(w * i / 20, h - 8);
  }
  for (let i = 1; i <= 5; i++) {
    ctx.moveTo(0, h * i / 6);
    ctx.lineTo(w, h * i / 6);
  }
  ctx.stroke();
  ctx.fillStyle = "#b9ee85";
  ctx.fillRect(0, h / 2, w, 1);
  peaks.forEach((p, i) => {
    const height = Math.min(1, Math.sqrt(p)) * (h - 16);
    ctx.fillRect(i * w / peaks.length, (h - height) / 2, Math.max(1, w / peaks.length - 1), height);
  });
}
new ResizeObserver(draw).observe(canvas);

function release(session) {
  clearTimeout(session.timeout);
  cancelAnimationFrame(session.frame);
  session.stream?.getTracks().forEach(track => track.stop());
  session.source?.disconnect();
  if (session.node) {
    session.node.port.close();
    session.node.disconnect();
  }
  if (session.ctx && session.ctx.state !== "closed") session.ctx.close().catch(() => {});
}

function resetButton() {
  record.disabled = false;
  byId("keepAudio").disabled = false;
  record.classList.remove("recording");
  byId("buttonText").textContent = "Record again";
}

async function start() {
  record.disabled = true;
  byId("keepAudio").disabled = true;
  player.pause();
  const signedIn = VocalJournal.signedIn();
  const session = {
    count: 0, signedIn, keepAudio: signedIn && byId("keepAudio").checked, version: sessionVersion,
  };
  pending = session;
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw Error("Open the local studio in a browser with microphone access.");
    hint.textContent = "Allow microphone access to start recording.";
    session.ctx = new AudioContext();
    await session.ctx.resume();
    session.stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1 } });
    if (session.version !== sessionVersion) return release(session);
    await session.ctx.audioWorklet.addModule("capture.js");
    if (session.version !== sessionVersion) return release(session);
    session.source = session.ctx.createMediaStreamSource(session.stream);
    session.node = new AudioWorkletNode(session.ctx, "microphone-capture", { channelCount: 1, channelCountMode: "explicit" });
    session.samples = new Float32Array(5 * session.ctx.sampleRate);
    peaks.fill(0);
    showScores(null);
    player.hidden = true;
    player.removeAttribute("src");
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = null;
    pending = null;
    capture = session;
    session.node.port.onmessage = ({ data }) => {
      if (capture !== session) return;
      const part = data.subarray(0, session.samples.length - session.count);
      session.samples.set(part, session.count);
      for (let i = 0; i < part.length; i++) {
        const bin = Math.floor((session.count + i) * peaks.length / session.samples.length);
        peaks[bin] = Math.max(peaks[bin], Math.abs(part[i]));
      }
      session.count += part.length;
      if (session.count === session.samples.length) finish();
    };
    session.source.connect(session.node).connect(session.ctx.destination);
    session.stream.getAudioTracks()[0].onended = () => { if (capture === session) finish(); };
    const update = () => {
      draw();
      byId("timer").textContent = (session.count / session.ctx.sampleRate).toFixed(1) + " / 5.0 s";
      session.frame = requestAnimationFrame(update);
    };
    update();
    session.timeout = setTimeout(() => { if (capture === session) finish(); }, 5500);
    hint.textContent = "Recording… Stop when you finish your phrase.";
    byId("captureState").textContent = "RECORDING";
    byId("buttonText").textContent = "Stop and analyze";
    record.classList.add("recording");
    record.disabled = false;
  } catch (error) {
    release(session);
    if (session.version !== sessionVersion) return;
    pending = null;
    capture = null;
    hint.textContent = error.name === "NotAllowedError" ? "Microphone access was denied. Allow it in your browser and try again." : error.message;
    resetButton();
  }
}

function makeWav(pcm) {
  const head = new ArrayBuffer(44);
  const view = new DataView(head);
  const write = (offset, str) => [...str].forEach((c, i) => view.setUint8(offset + i, c.charCodeAt(0)));
  write(0, "RIFF");
  view.setUint32(4, 36 + pcm.byteLength, true);
  write(8, "WAVEfmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, 16000, true);
  view.setUint32(28, 32000, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  write(36, "data");
  view.setUint32(40, pcm.byteLength, true);
  return new Blob([head, pcm], {type: "audio/wav"});
}

async function finish() {
  const session = capture;
  if (!session) return;
  capture = null;
  record.disabled = true;
  const rate = session.ctx.sampleRate;
  release(session);
  const duration = session.count / rate;
  byId("timer").textContent = duration.toFixed(1) + " / 5.0 s";
  draw();
  try {
    if (duration < 0.5) throw Error("Record at least half a second of speech and try again.");
    byId("buttonText").textContent = "Analyzing…";
    byId("captureState").textContent = "RECORDED WAVEFORM";
    hint.textContent = "Analyzing your recording locally…";
    const off = new OfflineAudioContext(1, Math.round(duration * 16000), 16000);
    const buffer = off.createBuffer(1, session.count, rate);
    buffer.copyToChannel(session.samples.subarray(0, session.count), 0);
    const source = off.createBufferSource();
    source.buffer = buffer;
    source.connect(off.destination);
    source.start();
    const audio = (await off.startRendering()).getChannelData(0);
    if (session.version !== sessionVersion) return;
    const pcm = Int16Array.from(audio, value => Math.round(Math.min(1, Math.max(-1, value)) * 32767));
    previewUrl = URL.createObjectURL(makeWav(pcm));
    player.src = previewUrl;
    player.hidden = false;
    const result = await VocalJournal.request("analyze", {
      method: "POST",
      credentials: session.signedIn ? "same-origin" : "omit",
      headers: {"Content-Type": "application/octet-stream", "X-Keep-Audio": session.keepAudio ? "1" : "0"},
      body: pcm.buffer
    });
    if (session.version !== sessionVersion) return;
    showScores(result.scores);
    if (result.id) {
      hint.textContent = "Check-in saved to your journal.";
      VocalJournal.entrySaved();
    } else {
      hint.textContent = "Analysis complete. Your guest result is available for this visit.";
      if (session.signedIn) VocalJournal.sessionExpired();
    }
  } catch (error) {
    if (session.version === sessionVersion) {
      hint.textContent = error.message;
    }
  } finally {
    if (session.version === sessionVersion) resetButton();
  }
}

record.addEventListener("click", () => capture ? finish() : start());
function clearCapture() {
  sessionVersion++;
  if (pending) release(pending);
  if (capture) release(capture);
  pending = null;
  capture = null;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  player.pause();
  player.hidden = true;
  player.removeAttribute("src");
  player.load();
  peaks.fill(0);
  draw();
  showScores(null);
  resetButton();
  byId("buttonText").textContent = "Start recording";
  byId("captureState").textContent = "INPUT WAVEFORM";
  byId("timer").textContent = "0.0 / 5.0 s";
  byId("keepAudio").checked = false;
  hint.textContent = "Speak naturally for up to five seconds.";
}

document.addEventListener("journal-session-changed", clearCapture);
window.addEventListener("pagehide", clearCapture);
showScores(null);
