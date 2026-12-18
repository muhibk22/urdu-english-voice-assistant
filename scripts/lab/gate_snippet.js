// ---------- noise gate and push-to-talk (same code on the Call page and the ASR Lab) ----------
// The microphone sends 40 ms frames. With the gate on, a frame passes only while the sound is clearly
// louder than the room's own noise (measured by "Calibrate noise"); otherwise silence is sent in its
// place, so the speech detector never hears the fan or the room. Frames are delayed by 80 ms so the
// gate can open just before a word starts, and it stays open 400 ms after the voice drops so word
// endings are kept. With push-to-talk on, audio passes only while the button or the Space bar is held.
const GATE = {floor: null, on: false, ptt: false, held: false, margin: 3.2, hang: 0, queue: [], calibrating: null};
const SILENT = () => new Int16Array(640).buffer;
const dB = v => (20 * Math.log10(Math.max(v, 1e-6))).toFixed(0);
try {
  const saved = JSON.parse(localStorage.getItem("noiseGate") || "null");
  if (saved?.floor) { GATE.floor = saved.floor; GATE.on = !!saved.on; }
  GATE.ptt = localStorage.getItem("pushToTalk") === "1";
} catch {}
function gateFrame(pcm, rms) {
  if (GATE.calibrating) GATE.calibrating.push(rms);
  GATE.queue.push({pcm, rms});
  if (GATE.queue.length < 3) return null;  // 80 ms look-ahead
  const frame = GATE.queue.shift();
  if (GATE.ptt) return GATE.held ? frame.pcm : SILENT();
  if (!GATE.on || !GATE.floor) return frame.pcm;
  const loud = [frame, ...GATE.queue].some(f => f.rms >= GATE.floor * GATE.margin);
  GATE.hang = loud ? 10 : Math.max(0, GATE.hang - 1);
  return GATE.hang > 0 ? frame.pcm : SILENT();
}
function gateOpen() { return GATE.ptt ? GATE.held : !GATE.on || GATE.hang > 0; }
function gateSave() {
  try { localStorage.setItem("noiseGate", JSON.stringify({floor: GATE.floor, on: GATE.on})); localStorage.setItem("pushToTalk", GATE.ptt ? "1" : ""); } catch {}
}
function gateInfo() {
  if (!GATE.floor) return "not calibrated";
  return `room ${dB(GATE.floor)} dB · speech above ${dB(GATE.floor * GATE.margin)} dB`;
}
async function calibrate(onDone) {  // 2 s of the room: the gate opens well above its loudest steady noise
  GATE.calibrating = [];
  await new Promise(r => setTimeout(r, 2000));
  const xs = GATE.calibrating.sort((a, b) => a - b); GATE.calibrating = null;
  if (xs.length < 20) return onDone("Start the microphone first, then calibrate in a quiet moment.");
  GATE.floor = Math.max(xs[Math.floor(xs.length * 0.9)], 0.002);
  GATE.on = true; gateSave(); onDone(null);
}
function setupTalkButton(button) {  // hold the button, or Space outside text fields
  const down = () => { if (!GATE.ptt) return; GATE.held = true; button.classList.add("down"); button.setAttribute("aria-pressed", "true"); };
  const up = () => { GATE.held = false; button.classList.remove("down"); button.setAttribute("aria-pressed", "false"); };
  button.addEventListener("pointerdown", e => { e.preventDefault(); button.setPointerCapture?.(e.pointerId); down(); });
  button.addEventListener("pointerup", up); button.addEventListener("pointercancel", up); button.addEventListener("lostpointercapture", up);
  const typing = el => el && (el.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(el.tagName));
  document.addEventListener("keydown", e => { if (e.code === "Space" && GATE.ptt && !e.repeat && !typing(document.activeElement)) { e.preventDefault(); down(); } });
  document.addEventListener("keyup", e => { if (e.code === "Space" && GATE.ptt) up(); });
  window.addEventListener("blur", up);
}
