// app.js: drawing, MNIST-style preprocessing and showing the prediction.
// The model math (45 matches + voting) is in model.js.

const pad = document.getElementById("pad");
const ctx = pad.getContext("2d", { willReadFrequently: true });
const preview = document.getElementById("preview");
const previewCtx = preview.getContext("2d");
const statusEl = document.getElementById("status");
const digitEl = document.getElementById("digit");
const confEl = document.getElementById("conf");
const barsEl = document.getElementById("bars");
const predictBtn = document.getElementById("predict");
const liveBox = document.getElementById("live");

let model = null; // filled by loadModel()

// ---------------------------------------------------------------------------
// 1. Drawing (pointer events = mouse, pen and touch with one API)
// ---------------------------------------------------------------------------
const BRUSH = 20; // in canvas pixels (canvas is 280 wide, MNIST strokes ~2px of 28)

function clearPad() {
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, pad.width, pad.height); // black, not transparent
  previewCtx.fillStyle = "#000";
  previewCtx.fillRect(0, 0, 28, 28);
  digitEl.textContent = "–";
  confEl.textContent = "Draw a digit";
  renderBars(null);
}

// On a phone, CSS may show the canvas smaller than 280px. Convert the pointer
// position from screen pixels to canvas pixels, or strokes land in the wrong place.
function toCanvas(e) {
  const r = pad.getBoundingClientRect();
  return {
    x: ((e.clientX - r.left) * pad.width) / r.width,
    y: ((e.clientY - r.top) * pad.height) / r.height,
  };
}

let drawing = false;
let last = null;

pad.addEventListener("pointerdown", (e) => {
  drawing = true;
  pad.setPointerCapture(e.pointerId); // keep getting moves even outside the canvas
  last = toCanvas(e);
  strokeTo(last); // a single tap draws a dot
});
pad.addEventListener("pointermove", (e) => {
  if (!drawing) return;
  const p = toCanvas(e);
  strokeTo(p);
  last = p;
  if (liveBox.checked) schedulePredict();
});
const stop = () => {
  if (!drawing) return;
  drawing = false;
  if (liveBox.checked) schedulePredict();
};
pad.addEventListener("pointerup", stop);
pad.addEventListener("pointercancel", stop);

function strokeTo(p) {
  ctx.strokeStyle = "#fff";
  ctx.lineWidth = BRUSH;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.beginPath();
  ctx.moveTo(last.x, last.y);
  ctx.lineTo(p.x, p.y);
  ctx.stroke();
}

// Live prediction, throttled: at most once every 120 ms.
let timer = null;
function schedulePredict() {
  if (timer) return;
  timer = setTimeout(() => {
    timer = null;
    runPrediction();
  }, 120);
}

// ---------------------------------------------------------------------------
// 2. Preprocessing: make the drawing look like an MNIST image.
//    MNIST recipe: digit scaled to fit a 20x20 box (keeping aspect ratio),
//    anti-aliased, then placed in a 28x28 image so that its CENTER OF MASS
//    is at the center.
// ---------------------------------------------------------------------------
function preprocess() {
  const W = pad.width, H = pad.height;
  const data = ctx.getImageData(0, 0, W, H).data; // RGBA bytes

  // a. Grayscale: white strokes on black, so R = G = B. Use the red channel.
  // b. Bounding box of the "ink" (pixels brighter than a small threshold).
  let minX = W, minY = H, maxX = -1, maxY = -1;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (data[(y * W + x) * 4] > 20) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX < 0) return null; // empty canvas

  // c. Crop and resize so the LONGER side is 20 px, keeping the aspect ratio.
  const bw = maxX - minX + 1, bh = maxY - minY + 1;
  const scale = 20 / Math.max(bw, bh);
  const nw = Math.max(1, Math.round(bw * scale));
  const nh = Math.max(1, Math.round(bh * scale));
  const small = resizeSmooth(pad, minX, minY, bw, bh, nw, nh);
  const sd = small.getContext("2d").getImageData(0, 0, nw, nh).data;

  // d1. Center of mass of the small image: average pixel position,
  //     weighted by brightness.
  let mass = 0, cx = 0, cy = 0;
  for (let y = 0; y < nh; y++) {
    for (let x = 0; x < nw; x++) {
      const v = sd[(y * nw + x) * 4];
      mass += v; cx += x * v; cy += y * v;
    }
  }
  cx /= mass; cy /= mass;

  // d2. Paste into a 28x28 black image so the center of mass lands on the
  //     image center (13.5, 13.5 in pixel-index coordinates). Pixels pushed
  //     outside the 28x28 frame are dropped.
  const offX = Math.round(13.5 - cx), offY = Math.round(13.5 - cy);
  // e. Flatten row by row into 784 values in [0, 1].
  const x784 = new Float64Array(784);
  for (let y = 0; y < nh; y++) {
    for (let x = 0; x < nw; x++) {
      const tx = x + offX, ty = y + offY;
      if (tx < 0 || tx >= 28 || ty < 0 || ty >= 28) continue;
      x784[ty * 28 + tx] = sd[(y * nw + x) * 4] / 255;
    }
  }
  return x784;
}

// Shrink a region of a canvas with smoothing. Going from ~200 px to 20 px in
// one step skips pixels (aliasing), so we halve the size step by step and
// only do the last step to the exact size.
function resizeSmooth(src, sx, sy, sw, sh, tw, th) {
  let cur = document.createElement("canvas");
  cur.width = sw; cur.height = sh;
  cur.getContext("2d").drawImage(src, sx, sy, sw, sh, 0, 0, sw, sh);
  while (cur.width / 2 >= tw && cur.height / 2 >= th) {
    const next = document.createElement("canvas");
    next.width = Math.max(1, Math.floor(cur.width / 2));
    next.height = Math.max(1, Math.floor(cur.height / 2));
    const nctx = next.getContext("2d");
    nctx.imageSmoothingEnabled = true;
    nctx.imageSmoothingQuality = "high";
    nctx.drawImage(cur, 0, 0, next.width, next.height);
    cur = next;
  }
  const out = document.createElement("canvas");
  out.width = tw; out.height = th;
  const octx = out.getContext("2d");
  octx.fillStyle = "#000";
  octx.fillRect(0, 0, tw, th);
  octx.imageSmoothingEnabled = true;
  octx.imageSmoothingQuality = "high";
  octx.drawImage(cur, 0, 0, tw, th);
  return out;
}

// Draw the 784 values into the 28x28 preview canvas (CSS scales it up, pixelated).
function showPreview(x784) {
  const img = previewCtx.createImageData(28, 28);
  for (let i = 0; i < 784; i++) {
    const v = Math.round(x784[i] * 255);
    img.data[i * 4] = img.data[i * 4 + 1] = img.data[i * 4 + 2] = v;
    img.data[i * 4 + 3] = 255;
  }
  previewCtx.putImageData(img, 0, 0);
}

// ---------------------------------------------------------------------------
// 3. Predict and show the result.
// ---------------------------------------------------------------------------
function runPrediction() {
  if (!model) return;
  const x = preprocess();
  if (!x) {
    clearPad();
    return;
  }
  showPreview(x);
  const { digit, votes } = predictOvO(model, x);
  digitEl.textContent = digit;
  // Count how many digits share the top vote count: then the tie-break decided.
  const tied = votes.filter((v) => v === votes[digit]).length > 1;
  confEl.textContent = `won ${votes[digit]} of 9 matches` + (tied ? " (tie broken by match scores)" : "");
  renderBars(votes, digit);
}

// Bar chart with plain divs: one row per digit, width = votes / 9.
function renderBars(votes, best) {
  if (!barsEl.children.length) {
    for (let k = 0; k < 10; k++) {
      barsEl.insertAdjacentHTML(
        "beforeend",
        `<div class="bar"><span>${k}</span><div class="track"><div class="fill"></div></div><span class="pct"></span></div>`
      );
    }
  }
  [...barsEl.children].forEach((row, k) => {
    const v = votes ? votes[k] : 0;
    row.classList.toggle("best", votes !== null && k === best);
    row.querySelector(".fill").style.width = `${((v / 9) * 100).toFixed(1)}%`;
    row.querySelector(".pct").textContent = votes ? `${v} / 9` : "";
  });
}

// ---------------------------------------------------------------------------
// 4. Load the model. fetch() does not work from file://, so serve the folder
//    with a local server (see README).
// ---------------------------------------------------------------------------
async function loadModel() {
  try {
    const res = await fetch("model.json");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    model = await res.json();
    if (model.pairs.length !== 45 || model.W.length !== 45 || model.W[0].length !== model.input_size) {
      throw new Error("model.json has unexpected shapes");
    }
    statusEl.textContent = `Model loaded: one-vs-one (45 pairwise logistic regressions), test accuracy ${(model.test_accuracy * 100).toFixed(1)}% on MNIST.`;
    predictBtn.disabled = false;
  } catch (err) {
    statusEl.classList.add("error");
    statusEl.textContent =
      `Could not load model.json (${err.message}). Open this page through a local server, ` +
      `e.g. "cd web && python -m http.server 8000", not by double-clicking the file.`;
  }
}

predictBtn.addEventListener("click", runPrediction);
document.getElementById("clear").addEventListener("click", clearPad);

clearPad();
loadModel();
