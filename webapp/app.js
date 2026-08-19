"use strict";

const encoder = new TextEncoder();
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const elements = {
  heroToken: document.getElementById("heroToken"),
  heroBytes: document.getElementById("heroBytes"),
  heroCanvas: document.getElementById("heroCanvas"),
  heroByteCount: document.getElementById("heroByteCount"),
  tokenA: document.getElementById("tokenA"),
  tokenB: document.getElementById("tokenB"),
  bytesA: document.getElementById("bytesA"),
  bytesB: document.getElementById("bytesB"),
  byteCountA: document.getElementById("byteCountA"),
  byteCountB: document.getElementById("byteCountB"),
  studioLocality: document.getElementById("studioLocality"),
  studioLocalityValue: document.getElementById("studioLocalityValue"),
  fingerprintStrength: document.getElementById("fingerprintStrength"),
  fingerprintValue: document.getElementById("fingerprintValue"),
  resetStudio: document.getElementById("resetStudio"),
  phasorCanvas: document.getElementById("phasorCanvas"),
  similarityResult: document.getElementById("similarityResult"),
  similarityValue: document.getElementById("similarityValue"),
  resultKicker: document.getElementById("resultKicker"),
  resultText: document.getElementById("resultText"),
  resultNote: document.getElementById("resultNote"),
  gapBar: document.getElementById("gapBar"),
  gapValue: document.getElementById("gapValue"),
  localitySlider: document.getElementById("localitySlider"),
  localityPercent: document.getElementById("localityPercent"),
  spectrumDescription: document.getElementById("spectrumDescription"),
  neighborMatch: document.getElementById("neighborMatch"),
  recurrenceValue: document.getElementById("recurrenceValue"),
  kernelChart: document.getElementById("kernelChart"),
  rankChart: document.getElementById("rankChart"),
  rankButtons: document.getElementById("rankButtons"),
  rankReadout: document.getElementById("rankReadout"),
};

const state = {
  locality: 0.5,
  fingerprintScale: 0.15,
  animationPhase: 0,
  selectedK: 64,
  bytesA: [],
};

const presets = {
  typo: ["network", "netxwork"],
  swap: ["form", "from"],
  anagram: ["angel", "glean"],
  indic: [`${"क".repeat(11)}अ`, `${"क".repeat(11)}इ`],
};

function utf8(text) {
  return Array.from(encoder.encode(text));
}

function normalize(vector) {
  const norm = Math.sqrt(vector.reduce((sum, value) => sum + value * value, 0)) || 1;
  return vector.map((value) => value / norm);
}

function cosine(left, right) {
  let dot = 0;
  let leftNorm = 0;
  let rightNorm = 0;
  const size = Math.min(left.length, right.length);
  for (let index = 0; index < size; index += 1) {
    dot += left[index] * right[index];
    leftNorm += left[index] * left[index];
    rightNorm += right[index] * right[index];
  }
  return dot / (Math.sqrt(leftNorm * rightNorm) || 1);
}

function lowCoherenceColumns(count) {
  const columns = [];
  let value = 1;
  for (let index = 0; index < count; index += 1) {
    columns.push(value);
    value = (value * 42) % 257;
  }
  return columns;
}

const fourierColumns = lowCoherenceColumns(64);

function bytePhase(symbol, frequencyIndex) {
  return 2 * Math.PI * symbol * fourierColumns[frequencyIndex] / 257;
}

function frequencyBank(locality, count = 64) {
  const smoothCount = Math.round(count * locality);
  const broadCount = count - smoothCount;
  const frequencies = [];
  const smoothStart = 2 * Math.PI / (64 * 32);
  const smoothEnd = Math.PI / 6;
  for (let index = 0; index < smoothCount; index += 1) {
    const t = index / Math.max(smoothCount - 1, 1);
    frequencies.push(Math.exp(Math.log(smoothStart) + (Math.log(smoothEnd) - Math.log(smoothStart)) * t));
  }
  const goldenRatio = (1 + Math.sqrt(5)) / 2;
  for (let index = 0; index < broadCount; index += 1) {
    const fraction = ((index + 1) * goldenRatio) % 1;
    frequencies.push(Math.PI * (0.1 + 0.9 * fraction));
  }
  return frequencies;
}

function fingerprint(raw, count = 64) {
  let hash = 2166136261 >>> 0;
  for (const byte of raw) {
    hash ^= byte;
    hash = Math.imul(hash, 16777619) >>> 0;
  }
  hash ^= raw.length;
  const output = [];
  let value = hash;
  for (let index = 0; index < count; index += 1) {
    value = (value + 0x6d2b79f5) >>> 0;
    let mixed = value;
    mixed = Math.imul(mixed ^ (mixed >>> 15), mixed | 1);
    mixed ^= mixed + Math.imul(mixed ^ (mixed >>> 7), mixed | 61);
    mixed = (mixed ^ (mixed >>> 14)) >>> 0;
    output.push((mixed & 1 ? 1 : -1) / Math.sqrt(count));
  }
  return output;
}

function localCode(raw, locality = state.locality) {
  const frequencies = frequencyBank(locality);
  const symbols = [...raw, 256];
  const real = new Array(frequencies.length).fill(0);
  const imaginary = new Array(frequencies.length).fill(0);
  symbols.forEach((symbol, position) => {
    frequencies.forEach((frequency, index) => {
      const angle = bytePhase(symbol, index) + position * frequency;
      real[index] += Math.cos(angle);
      imaginary[index] += Math.sin(angle);
    });
  });
  return normalize([...real, ...imaginary]);
}

function lengthFeatures(length) {
  return normalize([
    Math.log1p(length) / Math.log1p(32),
    Math.sin(2 * Math.PI * length / 8),
    Math.cos(2 * Math.PI * length / 8),
    Math.sin(2 * Math.PI * length / 257),
    Math.cos(2 * Math.PI * length / 257),
  ]);
}

function combinedCode(raw, fingerprintScale = state.fingerprintScale, locality = state.locality) {
  const local = localCode(raw, locality);
  const guard = fingerprint(raw).map((value) => value * fingerprintScale);
  const length = lengthFeatures(raw.length).map((value) => value * 0.1);
  return normalize([...local, ...guard, ...length]);
}

function renderBytes(target, raw, className = "") {
  target.replaceChildren();
  const displayLimit = Math.min(raw.length, 32);
  raw.slice(0, displayLimit).forEach((byte, index) => {
    const item = document.createElement(className === "hero" ? "span" : "i");
    item.textContent = byte.toString(16).padStart(2, "0");
    item.title = `byte ${index}: ${byte}`;
    target.appendChild(item);
  });
  if (raw.length > displayLimit) {
    const more = document.createElement(className === "hero" ? "span" : "i");
    more.textContent = `+${raw.length - displayLimit}`;
    more.title = `${raw.length - displayLimit} more bytes are still encoded`;
    target.appendChild(more);
  }
  const eos = document.createElement(className === "hero" ? "span" : "i");
  eos.className = "eos";
  eos.textContent = "EOS";
  eos.title = `explicit end marker at position ${raw.length}`;
  target.appendChild(eos);
}

function resizeCanvas(canvas) {
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  const width = Math.max(1, canvas.clientWidth);
  const height = Math.max(1, canvas.clientHeight);
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const context = canvas.getContext("2d");
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  return context;
}

let heroContext = resizeCanvas(elements.heroCanvas);
let phasorContext = resizeCanvas(elements.phasorCanvas);

function renderHeroInput() {
  const raw = utf8(elements.heroToken.value);
  renderBytes(elements.heroBytes, raw, "hero");
  elements.heroByteCount.textContent = `${raw.length} + EOS`;
}

function drawHeroWaves() {
  const canvas = elements.heroCanvas;
  const context = heroContext;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  context.clearRect(0, 0, width, height);
  const raw = utf8(elements.heroToken.value);
  const samples = raw.length ? raw.slice(0, 6) : [0];
  const colors = ["#168a72", "#d59931", "#668cc8", "#d96751", "#4f9b89", "#9278ac"];
  const joinX = width * .72;

  context.lineWidth = 1.4;
  samples.forEach((byte, index) => {
    const baseline = 25 + index * Math.min(31, (height - 50) / samples.length);
    const amplitude = 7 + byte % 8;
    const speed = .035 + (byte % 7) * .006;
    context.beginPath();
    for (let x = 0; x <= joinX; x += 3) {
      const taper = 1 - .35 * x / joinX;
      const y = baseline + Math.sin(x * speed + byte / 19 + state.animationPhase + index * .55) * amplitude * taper;
      if (x === 0) context.moveTo(x, y); else context.lineTo(x, y);
    }
    context.strokeStyle = colors[index % colors.length];
    context.globalAlpha = .75;
    context.stroke();
    context.fillStyle = colors[index % colors.length];
    context.font = "8px ui-monospace, monospace";
    context.fillText(byte.toString(16).padStart(2, "0"), 2, baseline - 11);
  });
  context.globalAlpha = 1;

  const centerX = width * .86;
  const centerY = height * .48;
  const radius = Math.min(48, width * .1);
  context.beginPath();
  context.arc(centerX, centerY, radius, 0, 2 * Math.PI);
  context.fillStyle = "rgba(55,185,148,.08)";
  context.fill();
  context.strokeStyle = "rgba(22,138,114,.35)";
  context.stroke();
  samples.forEach((byte, index) => {
    const angle = bytePhase(byte, index) + state.animationPhase * .35;
    context.beginPath();
    context.moveTo(centerX, centerY);
    context.lineTo(centerX + Math.cos(angle) * radius * .78, centerY + Math.sin(angle) * radius * .78);
    context.strokeStyle = colors[index % colors.length];
    context.stroke();
  });
  context.fillStyle = "#0b2522";
  context.textAlign = "center";
  context.font = "700 8px ui-monospace, monospace";
  context.fillText("SUM", centerX, centerY + radius + 16);
  context.textAlign = "left";
}

function updateStudio() {
  const rawA = utf8(elements.tokenA.value);
  const rawB = utf8(elements.tokenB.value);
  state.bytesA = rawA;
  renderBytes(elements.bytesA, rawA);
  renderBytes(elements.bytesB, rawB);
  elements.byteCountA.textContent = `${rawA.length} bytes`;
  elements.byteCountB.textContent = `${rawB.length} bytes`;
  elements.studioLocalityValue.textContent = `${Math.round(state.locality * 100)}%`;
  elements.fingerprintValue.textContent = `${Math.round(state.fingerprintScale * 100)}%`;

  const localSimilarity = cosine(localCode(rawA), localCode(rawB));
  const combinedSimilarity = cosine(combinedCode(rawA), combinedCode(rawB));
  const distinct = elements.tokenA.value !== elements.tokenB.value;
  const identityGap = Math.max(0, localSimilarity - combinedSimilarity);
  elements.similarityValue.textContent = combinedSimilarity.toFixed(3);
  elements.gapBar.style.width = `${Math.min(100, identityGap * 500)}%`;
  elements.gapValue.textContent = identityGap > .0005 ? `−${identityGap.toFixed(3)} cosine` : "no added gap";

  elements.similarityResult.classList.remove("warning");
  if (!distinct) {
    elements.resultKicker.textContent = "SAME SURFACE";
    elements.resultText.textContent = "The codes intentionally coincide";
    elements.resultNote.textContent = "Identical UTF-8 sequences must map to the same deterministic code.";
  } else if (combinedSimilarity > .985) {
    elements.similarityResult.classList.add("warning");
    elements.resultKicker.textContent = "AUDIT THIS PAIR";
    elements.resultText.textContent = "Very high near-collision risk";
    elements.resultNote.textContent = "Increase identity strength or Fourier width, then rerun the vocabulary audit.";
  } else if (combinedSimilarity > .45) {
    elements.resultKicker.textContent = "RELATED + DISTINCT";
    elements.resultText.textContent = "A useful spelling neighborhood";
    elements.resultNote.textContent = "The wave geometry keeps a relationship while the guard preserves separation.";
  } else {
    elements.resultKicker.textContent = "CLEARLY DISTINCT";
    elements.resultText.textContent = "The spellings occupy separate regions";
    elements.resultNote.textContent = "The spectrum and identity lanes agree that this pair should remain apart.";
  }
  drawPhasors();
}

function drawArrow(context, fromX, fromY, toX, toY, color, width = 1.2) {
  const angle = Math.atan2(toY - fromY, toX - fromX);
  context.beginPath();
  context.moveTo(fromX, fromY);
  context.lineTo(toX, toY);
  context.strokeStyle = color;
  context.lineWidth = width;
  context.stroke();
  const size = width > 2 ? 7 : 4;
  context.beginPath();
  context.moveTo(toX, toY);
  context.lineTo(toX - size * Math.cos(angle - Math.PI / 6), toY - size * Math.sin(angle - Math.PI / 6));
  context.lineTo(toX - size * Math.cos(angle + Math.PI / 6), toY - size * Math.sin(angle + Math.PI / 6));
  context.closePath();
  context.fillStyle = color;
  context.fill();
}

function drawPhasors() {
  const canvas = elements.phasorCanvas;
  const context = phasorContext;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  context.clearRect(0, 0, width, height);
  const centerX = width * .5;
  const centerY = height * .52;
  const radius = Math.min(width, height) * .31;
  context.beginPath();
  context.arc(centerX, centerY, radius, 0, Math.PI * 2);
  context.strokeStyle = "rgba(255,255,255,.09)";
  context.stroke();
  context.beginPath();
  context.moveTo(centerX - radius - 22, centerY);
  context.lineTo(centerX + radius + 22, centerY);
  context.moveTo(centerX, centerY - radius - 22);
  context.lineTo(centerX, centerY + radius + 22);
  context.strokeStyle = "rgba(255,255,255,.055)";
  context.stroke();

  const raw = state.bytesA.length ? state.bytesA : [0];
  const sample = [...raw.slice(0, 8), 256];
  const frequency = frequencyBank(state.locality)[10];
  let sumX = 0;
  let sumY = 0;
  sample.forEach((byte, position) => {
    const angle = bytePhase(byte, 10) + position * frequency + state.animationPhase * .12;
    const x = Math.cos(angle);
    const y = Math.sin(angle);
    drawArrow(context, centerX, centerY, centerX + x * radius * .72, centerY - y * radius * .72, "rgba(122,224,195,.48)");
    sumX += x;
    sumY += y;
    context.fillStyle = byte === 256 ? "#e7a740" : "#8facA5";
    context.font = "8px ui-monospace, monospace";
    context.fillText(byte === 256 ? "EOS" : byte.toString(16).padStart(2, "0"), centerX + x * radius * .82 - 7, centerY - y * radius * .82);
  });
  const magnitude = Math.sqrt(sumX * sumX + sumY * sumY) || 1;
  const resultScale = radius * .9;
  drawArrow(context, centerX, centerY, centerX + sumX / magnitude * resultScale, centerY - sumY / magnitude * resultScale, "#e7a740", 3);
  context.fillStyle = "#dfece8";
  context.font = "9px ui-monospace, monospace";
  context.fillText("one of 64 frequency channels", 18, height - 18);
}

function kernelData(locality, maxOffset = 64) {
  const frequencies = frequencyBank(locality);
  return Array.from({ length: maxOffset + 1 }, (_, offset) => ({
    offset,
    value: frequencies.reduce((sum, frequency) => sum + Math.cos(frequency * offset), 0) / frequencies.length,
  }));
}

function renderKernel() {
  const data = kernelData(state.locality);
  const displayed = data.slice(0, 33);
  const width = 760;
  const height = 360;
  const margin = { top: 20, right: 20, bottom: 48, left: 52 };
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const x = (offset) => margin.left + offset / 32 * plotWidth;
  const y = (value) => margin.top + (1 - (value + .5) / 1.5) * plotHeight;
  const path = displayed.map((item, index) => `${index ? "L" : "M"}${x(item.offset).toFixed(2)},${y(item.value).toFixed(2)}`).join(" ");
  const area = `${path} L${x(32)},${y(-.5)} L${x(0)},${y(-.5)} Z`;
  const verticals = [0, 8, 16, 24, 32].map((tick) => `
    <line class="chart-grid" x1="${x(tick)}" x2="${x(tick)}" y1="${margin.top}" y2="${height - margin.bottom}" />
    <text class="chart-label" x="${x(tick)}" y="${height - 23}" text-anchor="middle">${tick}</text>`).join("");
  const horizontals = [-.5, 0, .5, 1].map((tick) => `
    <line class="${tick === 0 ? "chart-zero" : "chart-grid"}" x1="${margin.left}" x2="${width - margin.right}" y1="${y(tick)}" y2="${y(tick)}" />
    <text class="chart-label" x="${margin.left - 10}" y="${y(tick) + 3}" text-anchor="end">${tick.toFixed(1)}</text>`).join("");
  const dots = displayed.filter((item) => item.offset < 9 || item.offset % 4 === 0).map((item) => `
    <circle class="kernel-dot" cx="${x(item.offset)}" cy="${y(item.value)}" r="3.2"><title>Δ=${item.offset}, k=${item.value.toFixed(3)}</title></circle>`).join("");
  elements.kernelChart.innerHTML = `
    <defs><linearGradient id="kernelFill" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#37b994" stop-opacity=".28"/><stop offset="1" stop-color="#37b994" stop-opacity="0"/></linearGradient></defs>
    ${verticals}${horizontals}<path class="kernel-area" d="${area}"/><path class="kernel-line" d="${path}"/>${dots}
    <text class="chart-label" x="${margin.left + plotWidth / 2}" y="${height - 3}" text-anchor="middle">byte displacement Δ</text>`;

  const recurrence = Math.max(...data.slice(2).map((item) => item.value));
  elements.localityPercent.textContent = String(Math.round(state.locality * 100));
  elements.neighborMatch.textContent = data[1].value.toFixed(3);
  elements.recurrenceValue.textContent = recurrence.toFixed(3);
  if (state.locality < .3) {
    elements.spectrumDescription.textContent = "Mostly broad frequencies: positions are sharply distinguished, but a one-byte insertion can move a word far away.";
  } else if (state.locality > .7) {
    elements.spectrumDescription.textContent = "Mostly smooth frequencies: small shifts stay close, but reordered spellings need more help from the identity guard.";
  } else {
    elements.spectrumDescription.textContent = "A balanced bank keeps an order-sensitive backbone while allowing neighboring positions to remain related.";
  }
}

const rankData = [
  { k: 8, local: 7.784, combined: 9.105 },
  { k: 16, local: 14.839, combined: 17.035 },
  { k: 32, local: 22.128, combined: 24.984 },
  { k: 64, local: 34.598, combined: 38.504 },
  { k: 128, local: 44.717, combined: 49.310 },
  { k: 256, local: 51.492, combined: 56.485 },
];

function selectRank(k) {
  state.selectedK = k;
  const row = rankData.find((item) => item.k === k);
  elements.rankReadout.textContent = `K=${row.k} · ${row.combined.toFixed(2)} rank · ${2 * row.k + 69}D`;
  elements.rankButtons.querySelectorAll("button").forEach((button) => button.classList.toggle("active", Number(button.dataset.k) === k));
  renderRankChart();
}

function renderRankChart() {
  const width = 760;
  const height = 340;
  const margin = { top: 25, right: 22, bottom: 46, left: 50 };
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const x = (index) => margin.left + index / (rankData.length - 1) * plotWidth;
  const y = (value) => margin.top + (1 - value / 60) * plotHeight;
  const pathFor = (key) => rankData.map((item, index) => `${index ? "L" : "M"}${x(index).toFixed(1)},${y(item[key]).toFixed(1)}`).join(" ");
  const grids = [0, 20, 40, 60].map((tick) => `
    <line class="chart-grid" x1="${margin.left}" x2="${width - margin.right}" y1="${y(tick)}" y2="${y(tick)}"/>
    <text class="chart-label" x="${margin.left - 10}" y="${y(tick) + 3}" text-anchor="end">${tick}</text>`).join("");
  const points = rankData.map((item, index) => {
    const selected = item.k === state.selectedK ? 6 : 3.5;
    return `<circle class="rank-point-local" data-k="${item.k}" cx="${x(index)}" cy="${y(item.local)}" r="${selected}"><title>K=${item.k}, local rank=${item.local}</title></circle>
      <circle class="rank-point-combined" data-k="${item.k}" cx="${x(index)}" cy="${y(item.combined)}" r="${selected}"><title>K=${item.k}, combined rank=${item.combined}</title></circle>
      <text class="chart-label" x="${x(index)}" y="${height - 21}" text-anchor="middle">${item.k}</text>`;
  }).join("");
  elements.rankChart.innerHTML = `${grids}<path class="rank-local" d="${pathFor("local")}"/><path class="rank-combined" d="${pathFor("combined")}"/>${points}
    <text class="chart-label" x="${margin.left + plotWidth / 2}" y="${height - 2}" text-anchor="middle">frequency pairs K</text>`;
  elements.rankChart.querySelectorAll("[data-k]").forEach((point) => point.addEventListener("click", () => selectRank(Number(point.dataset.k))));
}

function initializeRankControls() {
  rankData.forEach((item) => {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.k = String(item.k);
    button.textContent = `K ${item.k}`;
    button.addEventListener("click", () => selectRank(item.k));
    elements.rankButtons.appendChild(button);
  });
  selectRank(64);
}

function resetStudio() {
  elements.tokenA.value = presets.typo[0];
  elements.tokenB.value = presets.typo[1];
  elements.studioLocality.value = "50";
  elements.localitySlider.value = "50";
  elements.fingerprintStrength.value = "15";
  state.locality = .5;
  state.fingerprintScale = .15;
  document.querySelectorAll("[data-preset]").forEach((button) => button.classList.toggle("active", button.dataset.preset === "typo"));
  updateStudio();
  renderKernel();
}

elements.heroToken.addEventListener("input", renderHeroInput);
[elements.tokenA, elements.tokenB].forEach((input) => input.addEventListener("input", () => {
  document.querySelectorAll("[data-preset]").forEach((button) => button.classList.remove("active"));
  updateStudio();
}));
document.querySelectorAll("[data-preset]").forEach((button) => button.addEventListener("click", () => {
  const pair = presets[button.dataset.preset];
  elements.tokenA.value = pair[0];
  elements.tokenB.value = pair[1];
  document.querySelectorAll("[data-preset]").forEach((candidate) => candidate.classList.toggle("active", candidate === button));
  updateStudio();
}));
elements.studioLocality.addEventListener("input", () => {
  state.locality = Number(elements.studioLocality.value) / 100;
  elements.localitySlider.value = elements.studioLocality.value;
  updateStudio();
  renderKernel();
});
elements.localitySlider.addEventListener("input", () => {
  state.locality = Number(elements.localitySlider.value) / 100;
  elements.studioLocality.value = elements.localitySlider.value;
  updateStudio();
  renderKernel();
});
elements.fingerprintStrength.addEventListener("input", () => {
  state.fingerprintScale = Number(elements.fingerprintStrength.value) / 100;
  updateStudio();
});
elements.resetStudio.addEventListener("click", resetStudio);

window.addEventListener("resize", () => {
  heroContext = resizeCanvas(elements.heroCanvas);
  phasorContext = resizeCanvas(elements.phasorCanvas);
  drawHeroWaves();
  drawPhasors();
});

function animate(time = 0) {
  state.animationPhase = time * .001;
  drawHeroWaves();
  drawPhasors();
  if (!reduceMotion) window.requestAnimationFrame(animate);
}

renderHeroInput();
updateStudio();
renderKernel();
initializeRankControls();
if (reduceMotion) {
  drawHeroWaves();
  drawPhasors();
} else {
  window.requestAnimationFrame(animate);
}
