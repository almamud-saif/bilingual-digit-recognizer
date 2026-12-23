"use strict";
const $ = (id) => document.getElementById(id);
const BN_DIGITS = ["০","১","২","৩","৪","৫","৬","৭","৮","৯"];
const state = {
  bangla: false, templates: [], learned: [], strokes: [], current: null,
  features: null, tourStep: -1,
};

function labelName(label) {
  const [lang, d] = label.split("_");
  return lang === "bangla" ? `বাংলা ${BN_DIGITS[d]}` : `English ${d}`;
}
function labelGlyph(label) {
  const [lang, d] = label.split("_");
  return lang === "bangla" ? BN_DIGITS[d] : d;
}
function toast(message) {
  const el = $("toast");
  el.textContent = message; el.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { el.hidden = true; }, 3200);
}

/* ---------- model: templates + shift augmentation + weighted kNN ---------- */

function shiftFeatures(f, dy, dx) {
  const out = new Float32Array(784);
  for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) {
    const sy = y - dy, sx = x - dx;
    if (sy >= 0 && sy < 28 && sx >= 0 && sx < 28) out[y * 28 + x] = f[sy * 28 + sx];
  }
  return out;
}

async function loadModel() {
  const res = await fetch("templates.json");
  const data = await res.json();
  const raw = Uint8Array.from(atob(data.data), (c) => c.charCodeAt(0));
  state.templates = data.labels.map((label, i) => ({
    label, file: data.files[i],
    features: Float32Array.from(raw.subarray(i * 784, (i + 1) * 784), (v) => v / 255),
  }));
  try {
    const learned = await (await fetch("/api/learned")).json();
    state.learned = (learned.samples || []).map((s) => ({
      label: s.label, file: "taught by you",
      features: Float32Array.from(s.features),
    }));
  } catch (e) { state.learned = []; }
  try {
    const saved = JSON.parse(localStorage.getItem("digit-recognizer-learned") || "[]");
    for (const s of saved) {
      if (s && s.label && Array.isArray(s.features) && s.features.length === 784) {
        state.learned.push({ label: s.label, file: "taught by you",
          features: Float32Array.from(s.features) });
      }
    }
  } catch (e) { /* browser storage unavailable */ }
  rebuildIndex();
  $("statusPill").innerHTML = `<span class="dot"></span>${state.templates.length} training images` +
    (state.learned.length ? ` + ${state.learned.length} taught` : "");
  updateLearnedHint();
}

function rebuildIndex() {
  state.index = [];
  for (const t of [...state.templates, ...state.learned]) {
    for (const [dy, dx] of [[0,0],[-1,0],[1,0],[0,-1],[0,1],[-1,-1],[1,1]]) {
      state.index.push({ label: t.label, file: t.file, base: t,
                         features: shiftFeatures(t.features, dy, dx) });
    }
  }
}

function predict(features) {
  const scored = [];
  for (const t of state.index) {
    let d = 0;
    const f = t.features;
    for (let i = 0; i < 784; i++) { const diff = features[i] - f[i]; d += diff * diff; }
    scored.push({ d, label: t.label, file: t.file, base: t.base });
  }
  scored.sort((a, b) => a.d - b.d);
  const votes = new Map();
  for (const s of scored.slice(0, 3)) {
    votes.set(s.label, (votes.get(s.label) || 0) + 1 / (s.d + 0.05));
  }
  // wider vote for a readable confidence spread
  const wide = new Map();
  for (const s of scored.slice(0, 100)) {
    wide.set(s.label, (wide.get(s.label) || 0) + 1 / (s.d + 0.05));
  }
  const total = [...wide.values()].reduce((a, b) => a + b, 0);
  const ranked = [...wide.entries()]
    .map(([label, score]) => ({ label, pct: Math.round(100 * score / total) }))
    .sort((a, b) => b.pct - a.pct);
  const winner = [...votes.entries()].sort((a, b) => b[1] - a[1])[0][0];
  ranked.sort((a, b) => (b.label === winner) - (a.label === winner) || b.pct - a.pct);
  const nearest = [];
  const seen = new Set();
  for (const s of scored) {
    if (seen.has(s.base)) continue;
    seen.add(s.base); nearest.push(s);
    if (nearest.length === 5) break;
  }
  return { winner, ranked: ranked.slice(0, 3), nearest };
}

/* ---------- preprocessing: crop, centre, 28x28, blur ---------- */

function extractFeatures(sourceCanvas) {
  const w = sourceCanvas.width, h = sourceCanvas.height;
  const ctx = sourceCanvas.getContext("2d", { willReadFrequently: true });
  const px = ctx.getImageData(0, 0, w, h).data;
  let minX = w, minY = h, maxX = -1, maxY = -1;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = (y * w + x) * 4;
    const lum = 0.299 * px[i] + 0.587 * px[i + 1] + 0.114 * px[i + 2];
    if (lum < 160) {
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
    }
  }
  if (maxX < 0) return null;
  // white-on-black image? if most of the frame is "ink", invert first
  let inkCount = 0;
  for (let i = 0; i < px.length; i += 4) {
    const lum = 0.299 * px[i] + 0.587 * px[i + 1] + 0.114 * px[i + 2];
    if (lum < 160) inkCount++;
  }
  if (inkCount > (w * h) * 0.6) {
    const inv = document.createElement("canvas");
    inv.width = w; inv.height = h;
    const ictx = inv.getContext("2d");
    ictx.filter = "invert(1)";
    ictx.drawImage(sourceCanvas, 0, 0);
    return extractFeatures(inv);
  }
  const pad = 6;
  minX = Math.max(0, minX - pad); minY = Math.max(0, minY - pad);
  maxX = Math.min(w - 1, maxX + pad); maxY = Math.min(h - 1, maxY + pad);
  const cw = maxX - minX + 1, ch = maxY - minY + 1;
  const scale = 20 / Math.max(cw, ch);
  const nw = Math.max(1, Math.round(cw * scale));
  const nh = Math.max(1, Math.round(ch * scale));
  const small = document.createElement("canvas");
  small.width = 28; small.height = 28;
  const sctx = small.getContext("2d", { willReadFrequently: true });
  sctx.fillStyle = "#fff"; sctx.fillRect(0, 0, 28, 28);
  sctx.imageSmoothingEnabled = true;
  sctx.drawImage(sourceCanvas, minX, minY, cw, ch,
                 Math.round((28 - nw) / 2), Math.round((28 - nh) / 2), nw, nh);
  // blur to match the training templates (thin strokes -> soft features)
  const blurred = document.createElement("canvas");
  blurred.width = 28; blurred.height = 28;
  const bctx = blurred.getContext("2d", { willReadFrequently: true });
  bctx.fillStyle = "#fff"; bctx.fillRect(0, 0, 28, 28);
  try { bctx.filter = "blur(1.2px)"; } catch (e) { /* older browser */ }
  bctx.drawImage(small, 0, 0);
  const data = bctx.getImageData(0, 0, 28, 28).data;
  const features = new Float32Array(784);
  for (let i = 0; i < 784; i++) {
    const lum = 0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2];
    features[i] = (255 - lum) / 255;
  }
  return features;
}

function drawProcessed(features) {
  const canvas = $("processedCanvas");
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(28, 28);
  for (let i = 0; i < 784; i++) {
    const v = features ? Math.round(255 * (1 - features[i])) : 255;
    img.data[i * 4] = img.data[i * 4 + 1] = img.data[i * 4 + 2] = v;
    img.data[i * 4 + 3] = 255;
  }
  const tmp = document.createElement("canvas");
  tmp.width = 28; tmp.height = 28;
  tmp.getContext("2d").putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.clearRect(0, 0, 112, 112);
  ctx.drawImage(tmp, 0, 0, 112, 112);
}

function runPrediction() {
  const features = extractFeatures($("drawCanvas"));
  state.features = features;
  drawProcessed(features);
  if (!features) {
    $("bigPrediction").textContent = "?";
    $("predictionText").textContent = state.bangla
      ? "শুরু করতে একটা digit আঁকো।" : "Draw a digit to begin.";
    $("topList").innerHTML = ""; $("nearestRow").innerHTML = "";
    return;
  }
  const { winner, ranked, nearest } = predict(features);
  $("bigPrediction").textContent = labelGlyph(winner);
  $("predictionText").textContent = state.bangla
    ? `আমার মনে হয় এটা ${labelName(winner)}`
    : `I think this is ${labelName(winner)}`;
  $("topList").innerHTML = ranked.map((r) => `
    <div class="top-row"><span>${labelName(r.label)}</span>
      <div class="top-bar"><span style="width:${r.pct}%"></span></div>
      <span>${r.pct}%</span></div>`).join("");
  $("nearestRow").innerHTML = "";
  for (const n of nearest) {
    const item = document.createElement("div");
    item.className = "nearest-item";
    const c = document.createElement("canvas");
    c.width = 28; c.height = 28;
    const ctx = c.getContext("2d");
    const img = ctx.createImageData(28, 28);
    for (let i = 0; i < 784; i++) {
      const v = Math.round(255 * (1 - n.base.features[i]));
      img.data[i * 4] = img.data[i * 4 + 1] = img.data[i * 4 + 2] = v;
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    item.appendChild(c);
    item.appendChild(document.createTextNode(labelName(n.label)));
    item.title = n.file;
    $("nearestRow").appendChild(item);
  }
}

/* ---------- drawing ---------- */

const canvas = $("drawCanvas");
const dctx = canvas.getContext("2d");
function resetCanvas() {
  dctx.fillStyle = "#fff"; dctx.fillRect(0, 0, canvas.width, canvas.height);
  dctx.lineCap = "round"; dctx.lineJoin = "round"; dctx.strokeStyle = "#111";
}
function redraw() {
  resetCanvas();
  for (const stroke of state.strokes) {
    dctx.lineWidth = stroke.size;
    dctx.beginPath();
    stroke.points.forEach((p, i) => i ? dctx.lineTo(p.x, p.y) : dctx.moveTo(p.x, p.y));
    if (stroke.points.length === 1) dctx.lineTo(stroke.points[0].x + 0.1, stroke.points[0].y);
    dctx.stroke();
  }
}
function canvasPoint(event) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: (event.clientX - rect.left) * canvas.width / rect.width,
    y: (event.clientY - rect.top) * canvas.height / rect.height,
  };
}
canvas.addEventListener("pointerdown", (event) => {
  canvas.setPointerCapture(event.pointerId);
  state.current = { size: Number($("brushSize").value), points: [canvasPoint(event)] };
  state.strokes.push(state.current);
  redraw();
});
canvas.addEventListener("pointermove", (event) => {
  if (!state.current) return;
  state.current.points.push(canvasPoint(event));
  redraw();
});
function endStroke() {
  if (!state.current) return;
  state.current = null;
  runPrediction();
}
canvas.addEventListener("pointerup", endStroke);
canvas.addEventListener("pointercancel", endStroke);
$("clearBtn").addEventListener("click", () => { state.strokes = []; redraw(); runPrediction(); });
$("undoBtn").addEventListener("click", () => { state.strokes.pop(); redraw(); runPrediction(); });
$("uploadInput").addEventListener("change", (event) => {
  const file = event.target.files[0];
  if (!file) return;
  const img = new Image();
  img.onload = () => {
    state.strokes = [];
    resetCanvas();
    const scale = Math.min(canvas.width / img.width, canvas.height / img.height);
    const w = img.width * scale, h = img.height * scale;
    dctx.drawImage(img, (canvas.width - w) / 2, (canvas.height - h) / 2, w, h);
    URL.revokeObjectURL(img.src);
    runPrediction();
  };
  img.src = URL.createObjectURL(file);
});

/* ---------- teach mode ---------- */

function updateLearnedHint() {
  $("learnedHint").textContent = state.learned.length
    ? (state.bangla ? `${state.learned.length}টা শেখানো sample মনে আছে`
                    : `${state.learned.length} taught sample(s) remembered`)
    : "";
}
function buildTeachGrid() {
  const grid = $("teachGrid");
  grid.innerHTML = "";
  for (const lang of ["bangla", "english"]) {
    for (let d = 0; d <= 9; d++) {
      const label = `${lang}_${d}`;
      const btn = document.createElement("button");
      btn.type = "button"; btn.className = "teach-btn";
      btn.innerHTML = `${labelGlyph(label)}<small>${lang === "bangla" ? "বাংলা" : "English"}</small>`;
      btn.addEventListener("click", () => teach(label));
      grid.appendChild(btn);
    }
  }
}
async function teach(label) {
  if (!state.features) {
    toast(state.bangla ? "আগে একটা digit আঁকো।" : "Draw a digit first.");
    return;
  }
  const sample = { label, features: [...state.features].map((v) => Math.round(v * 1000) / 1000) };
  // Learn right away and remember in this browser, so teaching also
  // works on the live demo where there is no backend server.
  state.learned.push({ label, file: "taught by you", features: state.features });
  try {
    const saved = JSON.parse(localStorage.getItem("digit-recognizer-learned") || "[]");
    saved.push(sample);
    localStorage.setItem("digit-recognizer-learned", JSON.stringify(saved.slice(-500)));
  } catch (e) { /* still learned for this visit */ }
  rebuildIndex(); updateLearnedHint(); runPrediction();
  toast(state.bangla
    ? `শিখে নিলাম: এটা ${labelName(label)}। এই browser-এ মনে থাকবে।`
    : `Learned: this is ${labelName(label)}. I will remember it in this browser.`);
  // If the local Python backend is running, save there too.
  fetch("/api/learn", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(sample),
  }).catch(() => {});
}

/* ---------- text, guide, tour, quiz ---------- */

const TEXT = {
  en: {
    drawTitle: "Draw here",
    drawHint: "Draw BIG and clear, filling the box. Big digits are recognised much better, small drawings often give wrong answers.",
    brush: "Brush", undo: "Undo stroke", clear: "Clear", upload: "Upload image",
    processed: "This is what the model sees: your digit cropped, centred and shrunk to 28×28 — the step the original project was missing.",
    result: "Prediction", nearest: "Closest training images",
    teach: "Wrong? Teach it",
    teachHint: "Tap the correct digit. Your drawing is saved and used next time, so the app keeps improving.",
    explainTitle: "How it works",
    explain: "Your drawing is cropped to the digit, centred, and shrunk to 28×28 (784 numbers). The app compares it with all 421 original training images — each also shifted slightly in seven directions, so small position differences do not matter — and the three closest images vote, weighted by closeness. On the original data this scores about 68% in leave-one-out testing (each image predicted by all the others), up from about 27% for the original whole-image resize. The dataset is small (21 images per digit), so mistakes happen: use “Wrong? Teach it” and every correction makes your copy better.",
    guideTitle: "How to use it",
    guideSteps: [
      "<strong>Draw</strong> a Bangla or English digit in the box, big and clear.",
      "Lift the pen — the <strong>prediction and top 3</strong> appear by themselves.",
      "Check the <strong>closest training images</strong> to see why it guessed that.",
      "Wrong? Tap the <strong>correct digit</strong> below and it will remember your handwriting.",
    ],
    tryLabel: "Try: draw a sample digit for me",
    quizQ: "Why did the original project recognise drawn digits poorly?",
    quizOptions: [
      "Weka RandomForest cannot classify digits",
      "It shrank the whole canvas without cropping or centring the digit",
      "The images were JPEG instead of PNG",
    ],
    quizAnswer: 1,
    quizWhy: "Digits were small and in different positions, so after shrinking the whole canvas the same digit landed on different pixels every time. Cropping and centring first fixes most of that.",
  },
  bn: {
    drawTitle: "এখানে আঁকো",
    drawHint: "বড় করে স্পষ্টভাবে আঁকো, পুরো box জুড়ে। বড় করে আঁকলে ভালো চেনে, ছোট করে আঁকলে ভুল answer বেশি দেয়।",
    brush: "Brush", undo: "শেষ দাগ বাদ দাও", clear: "মুছে ফেলো", upload: "ছবি upload করো",
    processed: "Model এটাই দেখে: তোমার digit crop করে, মাঝখানে এনে 28×28 করা — আসল project-এ এই ধাপটাই ছিল না।",
    result: "Prediction", nearest: "সবচেয়ে কাছের training ছবি",
    teach: "ভুল হলো? শিখিয়ে দাও",
    teachHint: "ঠিক digit টায় tap করো। তোমার আঁকাটা save হয়ে পরেরবার কাজে লাগবে, ফলে app টা আরও ভালো হতে থাকবে।",
    explainTitle: "কীভাবে কাজ করে",
    explain: "তোমার আঁকাটা digit অনুযায়ী crop করে, মাঝখানে এনে 28×28 (784টা সংখ্যা) করা হয়। তারপর app টা সেটাকে আসল 421টা training ছবির সঙ্গে মেলায় — প্রতিটা ছবি সাত দিকে সামান্য সরিয়েও রাখা আছে, যাতে অবস্থানের ছোট পার্থক্যে সমস্যা না হয় — আর সবচেয়ে কাছের তিনটা ছবি দূরত্ব অনুযায়ী vote দেয়। আসল data-তে leave-one-out test-এ (প্রতিটা ছবি বাকি সব দিয়ে predict করে) এটা প্রায় 68% পায়, যেখানে পুরোনো পদ্ধতিতে ছিল মাত্র 27%। Dataset ছোট (প্রতি digit-এ 21টা ছবি), তাই ভুল হতেই পারে: “ভুল হলো? শিখিয়ে দাও” ব্যবহার করো, প্রতিটা সংশোধনে তোমার copy টা আরও ভালো হবে।",
    guideTitle: "কীভাবে ব্যবহার করবে",
    guideSteps: [
      "Box-এর ভিতরে বড় করে স্পষ্টভাবে একটা <strong>বাংলা বা English digit আঁকো</strong>।",
      "কলম তোলো — <strong>prediction আর top 3</strong> নিজে নিজেই আসবে।",
      "<strong>সবচেয়ে কাছের training ছবি</strong> দেখে বোঝো কেন এই guess টা করলো।",
      "ভুল হলে নিচে <strong>ঠিক digit টায়</strong> tap করো, তোমার হাতের লেখা মনে রেখে দেবে।",
    ],
    tryLabel: "Try করো: একটা নমুনা digit এঁকে দাও",
    quizQ: "আসল project টা আঁকা digit ঠিকমতো চিনতে পারতো না কেন?",
    quizOptions: [
      "Weka RandomForest digit classify করতে পারে না",
      "Digit crop বা center না করে পুরো canvas টাকেই ছোট করে ফেলতো",
      "ছবিগুলো PNG না হয়ে JPEG ছিল",
    ],
    quizAnswer: 1,
    quizWhy: "Digit গুলো ছোট করে নানা জায়গায় আঁকা ছিল, তাই পুরো canvas ছোট করলে একই digit প্রতিবার আলাদা pixel-এ পড়তো। আগে crop আর center করলেই বেশিরভাগ সমস্যা মিটে যায়।",
  },
};

function lang() { return state.bangla ? "bn" : "en"; }

function renderText() {
  const t = TEXT[lang()];
  $("drawTitle").textContent = t.drawTitle;
  $("drawHint").textContent = t.drawHint;
  $("brushLabel").textContent = t.brush;
  $("undoBtn").textContent = t.undo;
  $("clearBtn").textContent = t.clear;
  $("uploadLabel").textContent = t.upload;
  $("processedHint").textContent = t.processed;
  $("resultTitle").textContent = t.result;
  $("nearestTitle").textContent = t.nearest;
  $("teachTitle").textContent = t.teach;
  $("teachHint").textContent = t.teachHint;
  $("explainTitle").textContent = t.explainTitle;
  $("explanation").textContent = t.explain;
  $("banglaBtn").textContent = state.bangla ? "Read in English" : "বাংলায় বুঝাও";
  $("langBtn").textContent = state.bangla ? "English" : "বাংলা";
  $("labGuide").innerHTML = `<h2>${t.guideTitle}</h2>
    <ol>${t.guideSteps.map((s) => `<li>${s}</li>`).join("")}</ol>
    <div class="guide-actions">
      <button class="btn btn-primary btn-small" type="button" id="tryBtn">${t.tryLabel}</button>
      <button class="btn btn-small" type="button" id="openGuideBtn">${state.bangla ? "পুরো user guide পড়ো" : "Read the full user guide"}</button>
    </div>`;
  $("tryBtn").addEventListener("click", drawSample);
  $("openGuideBtn").addEventListener("click", openGuide);
  renderQuiz();
  updateLearnedHint();
}

function renderQuiz() {
  const t = TEXT[lang()];
  $("quizTitle").textContent = state.bangla ? "নিজেকে যাচাই করো" : "Check yourself";
  $("quizHint").textContent = state.bangla ? "একটা ছোট প্রশ্ন।" : "One small question.";
  $("quizQuestion").textContent = t.quizQ;
  $("quizFeedback").hidden = true;
  $("quizOptions").innerHTML = t.quizOptions.map((o, i) =>
    `<button type="button" class="quiz-option" data-option="${i}">${o}</button>`).join("");
  $("quizOptions").querySelectorAll(".quiz-option").forEach((btn) => {
    btn.addEventListener("click", () => {
      const picked = Number(btn.dataset.option);
      $("quizOptions").querySelectorAll(".quiz-option").forEach((el, i) => {
        el.classList.toggle("correct", i === t.quizAnswer);
        el.classList.toggle("wrong", i === picked && picked !== t.quizAnswer);
      });
      const fb = $("quizFeedback");
      fb.hidden = false;
      fb.innerHTML = `<strong>${picked === t.quizAnswer
        ? (state.bangla ? "ঠিক হয়েছে। " : "Correct. ")
        : (state.bangla ? "হয়নি, সবুজটাই ঠিক উত্তর। " : "Not quite — the green one is right. ")}</strong>${t.quizWhy}`;
    });
  });
}

/* sample digit: draw a Bangla ৭-like stroke path so users see it work */
function drawSample() {
  state.strokes = [{
    size: 17,
    points: [
      { x: 120, y: 110 }, { x: 210, y: 95 }, { x: 305, y: 105 },
      { x: 285, y: 165 }, { x: 235, y: 250 }, { x: 205, y: 335 },
    ],
  }, {
    size: 17,
    points: [{ x: 150, y: 205 }, { x: 235, y: 195 }, { x: 300, y: 210 }],
  }];
  redraw();
  runPrediction();
  toast(state.bangla ? "নমুনা digit আঁকা হলো। এবার নিজে এঁকে দেখো।"
                     : "Sample drawn. Now try your own digit.");
}

const GUIDE = {
  en: `<p>Just <strong>draw and watch</strong> — there is no Run button. Everything below also works in Bangla: press <strong>বাংলা</strong> at the top.</p>
  <div class="guide-section"><h3>1. Draw a digit</h3>
    <ol><li>Draw one Bangla (০–৯) or English (0–9) digit, big and clear, in the box.</li>
    <li>Lift the pen: the prediction, top 3 guesses and closest training images appear.</li>
    <li>Use <strong>Undo stroke</strong> or <strong>Clear</strong> to fix mistakes. You can also <strong>upload an image</strong> of a digit.</li></ol></div>
  <div class="guide-section"><h3>2. Teach it your handwriting</h3>
    <ol><li>If the prediction is wrong, tap the <strong>correct digit</strong> in the teach grid.</li>
    <li>Your drawing is saved on this computer and joins the training set immediately.</li>
    <li>Teach a few examples of each digit and it will recognise your style much better.</li></ol></div>
  <div class="guide-section"><h3>3. Honest expectations</h3>
    <p>The original dataset has only 21 images per digit, so expect roughly <strong>7 out of 10</strong> correct at first — better after teaching. The small 28×28 preview shows exactly what the model sees.</p></div>`,
  bn: `<p>শুধু <strong>আঁকো আর দেখো</strong> — Run button নেই। উপরে <strong>English</strong> চাপলে সব English হয়ে যাবে।</p>
  <div class="guide-section"><h3>১. Digit আঁকো</h3>
    <ol><li>Box-এর ভিতরে বড় করে স্পষ্টভাবে একটা বাংলা (০–৯) বা English (0–9) digit আঁকো।</li>
    <li>কলম তোলো: prediction, top 3 guess আর সবচেয়ে কাছের training ছবি আসবে।</li>
    <li>ভুল হলে <strong>শেষ দাগ বাদ দাও</strong> বা <strong>মুছে ফেলো</strong> ব্যবহার করো। Digit-এর <strong>ছবি upload</strong> করেও চেনা যায়।</li></ol></div>
  <div class="guide-section"><h3>২. তোমার হাতের লেখা শেখাও</h3>
    <ol><li>Prediction ভুল হলে teach grid-এ <strong>ঠিক digit টায়</strong> tap করো।</li>
    <li>তোমার আঁকাটা এই computer-এই save হয়ে সঙ্গে সঙ্গে training set-এ যোগ হয়।</li>
    <li>প্রতিটা digit-এর কয়েকটা করে example শেখালে তোমার লেখার ধরন অনেক ভালো চিনবে।</li></ol></div>
  <div class="guide-section"><h3>৩. সৎ প্রত্যাশা</h3>
    <p>আসল dataset-এ প্রতি digit-এ মাত্র 21টা ছবি, তাই শুরুতে মোটামুটি <strong>10টার মধ্যে 7টা</strong> ঠিক আশা করো — শেখানোর পর আরও ভালো হবে। ছোট 28×28 preview টা দেখায় model ঠিক কী দেখছে।</p></div>`,
};

function openGuide() {
  $("guideTitle").textContent = state.bangla ? "User guide — কীভাবে ব্যবহার করবে" : "User guide — how to use it";
  $("guideLangBtn").textContent = state.bangla ? "English" : "বাংলা";
  $("guideCloseBtn").textContent = state.bangla ? "বন্ধ করো" : "Close";
  $("guideBody").innerHTML = GUIDE[lang()] + '<img class="guide-shot" src="screenshots/app.png" alt="Screenshot of the Bilingual Digit Recognizer">';
  $("guideOverlay").hidden = false;
}
function closeGuide() { $("guideOverlay").hidden = true; }

const TOUR = [
  { en: ["Welcome", "This app recognises Bangla and English handwritten digits using your original 421 training images. Let me draw a sample for you."],
    bn: ["স্বাগতম", "এই app টা তোমার আসল 421টা training ছবি দিয়ে বাংলা আর English হাতে লেখা digit চেনে। একটা নমুনা এঁকে দেখাই।"],
    action: drawSample },
  { en: ["What the model sees", "Under the canvas is the 28×28 preview: your digit cropped and centred. The original project skipped this step, which is why it recognised drawings poorly."],
    bn: ["Model যা দেখে", "Canvas-এর নিচে 28×28 preview: তোমার digit crop করে মাঝখানে আনা। আসল project-এ এই ধাপটা ছিল না বলেই আঁকা digit ঠিকমতো চিনতো না।"] },
  { en: ["Why this guess?", "The closest training images are shown on the right. If they look like your digit, the guess is usually right."],
    bn: ["কেন এই guess?", "ডানদিকে সবচেয়ে কাছের training ছবিগুলো দেখানো হয়। সেগুলো তোমার digit-এর মতো দেখালে guess টা সাধারণত ঠিক হয়।"] },
  { en: ["Teach it", "When it is wrong, tap the correct digit in the teach grid. Your handwriting is saved and the app improves every time. Now draw your own digit."],
    bn: ["শিখিয়ে দাও", "ভুল হলে teach grid-এ ঠিক digit টায় tap করো। তোমার হাতের লেখা save থাকে আর app টা প্রতিবার আরও ভালো হয়। এবার নিজে একটা digit আঁকো।"],
    action: () => { state.strokes = []; redraw(); runPrediction(); } },
];

function showTourStep(step) {
  state.tourStep = Math.max(0, Math.min(TOUR.length - 1, step));
  const item = TOUR[state.tourStep];
  if (item.action) item.action();
  $("tourBanner").hidden = false;
  $("tourTitle").textContent = `${state.tourStep + 1}/${TOUR.length} · ${item[lang()][0]}`;
  $("tourText").textContent = item[lang()][1];
  $("tourBackBtn").disabled = state.tourStep === 0;
  $("tourNextBtn").textContent = state.tourStep === TOUR.length - 1
    ? (state.bangla ? "শেষ করো" : "Finish") : (state.bangla ? "পরেরটা" : "Next");
  $("tourBackBtn").textContent = state.bangla ? "আগেরটা" : "Back";
  $("tourEndBtn").textContent = state.bangla ? "Tour বন্ধ করো" : "End tour";
  window.scrollTo({ top: 0, behavior: "smooth" });
}
function endTour() { $("tourBanner").hidden = true; state.tourStep = -1; }

function setLanguage(bangla) {
  state.bangla = bangla;
  renderText();
  if (state.features) runPrediction();
  if (!$("guideOverlay").hidden) openGuide();
  try { localStorage.setItem("digit-lang", bangla ? "bn" : "en"); } catch (e) { /* ignore */ }
}

$("guideBtn").addEventListener("click", openGuide);
$("guideCloseBtn").addEventListener("click", closeGuide);
$("guideOverlay").addEventListener("click", (e) => { if (e.target === $("guideOverlay")) closeGuide(); });
document.addEventListener("keydown", (e) => { if (e.code === "Escape") { closeGuide(); endTour(); } });
$("guideLangBtn").addEventListener("click", () => setLanguage(!state.bangla));
$("langBtn").addEventListener("click", () => setLanguage(!state.bangla));
$("banglaBtn").addEventListener("click", () => setLanguage(!state.bangla));
$("tourBtn").addEventListener("click", () => showTourStep(0));
$("tourNextBtn").addEventListener("click", () => {
  if (state.tourStep >= TOUR.length - 1) endTour(); else showTourStep(state.tourStep + 1);
});
$("tourBackBtn").addEventListener("click", () => showTourStep(state.tourStep - 1));
$("tourEndBtn").addEventListener("click", endTour);
$("themeToggle").addEventListener("click", () => {
  const dark = document.documentElement.dataset.theme !== "dark";
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  $("themeToggle").textContent = dark ? "Light mode" : "Dark mode";
  try { localStorage.setItem("digit-theme", dark ? "dark" : "light"); } catch (e) { /* ignore */ }
});

(async function init() {
  try {
    if (localStorage.getItem("digit-lang") === "bn") state.bangla = true;
    if (localStorage.getItem("digit-theme") === "dark") {
      document.documentElement.dataset.theme = "dark";
      $("themeToggle").textContent = "Light mode";
    }
  } catch (e) { /* ignore */ }
  resetCanvas();
  buildTeachGrid();
  renderText();
  drawProcessed(null);
  try {
    await loadModel();
  } catch (e) {
    $("statusPill").innerHTML = "<span class='dot'></span>Model failed to load — restart the app";
    return;
  }
  const params = new URLSearchParams(location.search);
  if (params.get("sample") === "1") drawSample();
  if (params.get("guide") === "1") openGuide();
  if (params.get("tour") === "1") showTourStep(0);
})();
