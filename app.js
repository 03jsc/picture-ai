const state = {
  mode: "superres",
  brushActive: false,
  painting: false,
  sourceImage: null,
  outputImage: null,
  sourceDataUrl: "",
  outputDataUrl: "",
  hasMask: false,
  busy: false,
  maskHistory: [],
  brushTool: "paint",
  lastPaintPoint: null,
  previewZoom: 1,
  previewPan: { x: 0, y: 0 },
  previewDrag: null,
  outputCanvas: document.createElement("canvas"),
  maskStore: document.createElement("canvas"),
};

const els = {
  uploadButton: document.querySelector("#uploadButton"),
  resetButton: document.querySelector("#resetButton"),
  downloadButton: document.querySelector("#downloadButton"),
  fileInput: document.querySelector("#fileInput"),
  dropZone: document.querySelector("#dropZone"),
  compareFrame: document.querySelector("#compareFrame"),
  beforeCanvas: document.querySelector("#beforeCanvas"),
  afterCanvas: document.querySelector("#afterCanvas"),
  maskCanvas: document.querySelector("#maskCanvas"),
  afterLayer: document.querySelector("#afterLayer"),
  splitLine: document.querySelector("#splitLine"),
  compareRange: document.querySelector("#compareRange"),
  imageMeta: document.querySelector("#imageMeta"),
  outputMeta: document.querySelector("#outputMeta"),
  modelStatus: document.querySelector("#modelStatus"),
  statusBox: document.querySelector("#statusBox"),
  formatSelect: document.querySelector("#formatSelect"),
  quality: document.querySelector("#quality"),
  qualityValue: document.querySelector("#qualityValue"),
  modeSegments: Array.from(document.querySelectorAll(".segment[data-mode]")),
  superresControls: document.querySelector("#superresControls"),
  inpaintControls: document.querySelector("#inpaintControls"),
  runSuperresButton: document.querySelector("#runSuperresButton"),
  runInpaintButton: document.querySelector("#runInpaintButton"),
  srModel: document.querySelector("#srModel"),
  scaleButtons: Array.from(document.querySelectorAll(".segment[data-scale]")),
  faceModel: document.querySelector("#faceModel"),
  restoreStrength: document.querySelector("#restoreStrength"),
  restoreStrengthValue: document.querySelector("#restoreStrengthValue"),
  faceStrength: document.querySelector("#faceStrength"),
  faceStrengthValue: document.querySelector("#faceStrengthValue"),
  denoise: document.querySelector("#denoise"),
  denoiseValue: document.querySelector("#denoiseValue"),
  sharpness: document.querySelector("#sharpness"),
  sharpnessValue: document.querySelector("#sharpnessValue"),
  rightsCheck: document.querySelector("#rightsCheck"),
  brushButton: document.querySelector("#brushButton"),
  eraseButton: document.querySelector("#eraseButton"),
  undoMaskButton: document.querySelector("#undoMaskButton"),
  inpaintMethod: document.querySelector("#inpaintMethod"),
  diffusionControls: document.querySelector("#diffusionControls"),
  showMask: document.querySelector("#showMask"),
  preserveText: document.querySelector("#preserveText"),
  watermarkMargin: document.querySelector("#watermarkMargin"),
  watermarkMarginValue: document.querySelector("#watermarkMarginValue"),
  brushSize: document.querySelector("#brushSize"),
  brushSizeValue: document.querySelector("#brushSizeValue"),
  autoMarkButton: document.querySelector("#autoMarkButton"),
  clearMaskButton: document.querySelector("#clearMaskButton"),
  steps: document.querySelector("#steps"),
  stepsValue: document.querySelector("#stepsValue"),
  prompt: document.querySelector("#prompt"),
};

const contexts = {
  before: els.beforeCanvas.getContext("2d", { willReadFrequently: true }),
  after: els.afterCanvas.getContext("2d", { willReadFrequently: true }),
  mask: els.maskCanvas.getContext("2d", { willReadFrequently: true }),
  output: state.outputCanvas.getContext("2d", { willReadFrequently: true }),
  maskStore: state.maskStore.getContext("2d", { willReadFrequently: true }),
};

function init() {
  wireEvents();
  setCompare(50);
  updateModeControls();
  updateValueLabels();
  updateInpaintMethod();
  setBusy(false);
  refreshLucide();
  detectModelStatus();
  setStatus("准备就绪");
}

function wireEvents() {
  els.uploadButton.addEventListener("click", () => els.fileInput.click());
  els.fileInput.addEventListener("change", (event) => {
    loadFiles(event.target.files);
    event.target.value = "";
  });
  els.resetButton.addEventListener("click", resetAll);
  els.downloadButton.addEventListener("click", downloadImage);
  els.compareRange.addEventListener("input", () => setCompare(Number(els.compareRange.value)));
  els.modeSegments.forEach((button) => {
    button.addEventListener("click", () => setMode(button.dataset.mode || "superres"));
  });
  els.runSuperresButton.addEventListener("click", runSuperResolution);
  els.runInpaintButton.addEventListener("click", runInpaint);
  els.brushButton.addEventListener("click", () => setBrushMode(!state.brushActive || state.brushTool !== "paint"));
  els.eraseButton.addEventListener("click", () => setBrushMode(true, "erase"));
  els.undoMaskButton.addEventListener("click", undoMask);
  els.inpaintMethod.addEventListener("change", updateInpaintMethod);
  els.showMask.addEventListener("change", redrawMaskPreview);
  els.watermarkMargin.addEventListener("input", () => {
    els.watermarkMarginValue.textContent = `${els.watermarkMargin.value} px`;
    setStatus("边缘补偿已更改，重新识别水印后生效");
  });
  els.preserveText.addEventListener("change", () => setStatus("笔画保护已更改，重新识别水印后生效"));
  els.autoMarkButton.addEventListener("click", autoMarkWatermarks);
  els.clearMaskButton.addEventListener("click", () => { saveMaskHistory(); clearMask(); });
  els.faceStrength.addEventListener("input", updateValueLabels);
  els.restoreStrength.addEventListener("input", updateValueLabels);
  els.srModel.addEventListener("change", updateSuperresControls);
  els.faceModel.addEventListener("change", updateSuperresControls);
  els.scaleButtons.forEach((button) => {
    button.addEventListener("click", () => selectScale(button.dataset.scale));
  });
  els.denoise.addEventListener("input", updateValueLabels);
  els.sharpness.addEventListener("input", updateValueLabels);
  els.brushSize.addEventListener("input", updateValueLabels);
  els.steps.addEventListener("input", updateValueLabels);
  els.dropZone.addEventListener("click", () => els.fileInput.click());
  ["dragenter", "dragover"].forEach((name) => {
    els.dropZone.addEventListener(name, (event) => {
      event.preventDefault();
      els.dropZone.classList.add("dragging");
    });
  });
  ["dragleave", "drop"].forEach((name) => {
    els.dropZone.addEventListener(name, (event) => {
      event.preventDefault();
      els.dropZone.classList.remove("dragging");
    });
  });
  els.dropZone.addEventListener("drop", (event) => loadFiles(event.dataTransfer.files));
  els.maskCanvas.addEventListener("pointerdown", startPaint);
  els.maskCanvas.addEventListener("pointermove", paint);
  els.maskCanvas.addEventListener("pointerup", stopPaint);
  els.maskCanvas.addEventListener("pointercancel", stopPaint);
  els.maskCanvas.addEventListener("pointerleave", stopPaint);
  els.compareFrame.addEventListener("pointerdown", startPreviewPan);
  els.compareFrame.addEventListener("pointermove", movePreviewPan);
  els.compareFrame.addEventListener("pointerup", endPreviewPan);
  els.compareFrame.addEventListener("pointercancel", endPreviewPan);
  els.compareFrame.addEventListener("wheel", handlePreviewWheel, { passive: false });
  window.addEventListener("resize", () => {
    if (state.sourceImage) drawPreview();
  });
}

function setMode(mode) {
  if (state.busy) return;
  state.mode = mode === "inpaint" ? "inpaint" : "superres";
  setBrushMode(false);
  updateModeControls();
  redrawMaskPreview();
  setStatus(state.mode === "inpaint" ? "已切换到去水印" : "已切换到高清恢复");
}

function updateModeControls() {
  const inpaint = state.mode === "inpaint";
  els.modeSegments.forEach((button) => {
    const active = button.dataset.mode === state.mode;
    button.classList.toggle("active", active);
  });
  els.superresControls.hidden = inpaint;
  els.inpaintControls.hidden = !inpaint;
}

function updateValueLabels() {
  els.restoreStrengthValue.textContent = els.restoreStrength.value;
  els.denoiseValue.textContent = els.denoise.value;
  els.sharpnessValue.textContent = els.sharpness.value;
  els.faceStrengthValue.textContent = els.faceStrength.value;
  els.brushSizeValue.textContent = els.brushSize.value;
  els.stepsValue.textContent = els.steps.value;
  els.qualityValue.textContent = els.quality.value;
}

function setCompare(value) {
  els.compareRange.value = String(value);
  const split = `${value}%`;
  document.documentElement.style.setProperty("--split", split);
  els.afterLayer.style.clipPath = `inset(0 0 0 ${split})`;
  els.splitLine.style.left = split;
}

function loadFiles(fileList) {
  if (state.busy) return;
  const file = Array.from(fileList || []).find((item) => item.type.startsWith("image/"));
  if (!file) {
    setStatus("请选择图片文件");
    return;
  }
  const reader = new FileReader();
  reader.onload = () => loadImage(reader.result, file.name);
  reader.onerror = () => setStatus("图片读取失败");
  reader.readAsDataURL(file);
}

function loadImage(dataUrl, name) {
  const img = new Image();
  img.onload = () => {
    state.sourceImage = img;
    // Submit the same oriented/color-decoded pixels the canvas displays.
    const sourceCanvas = document.createElement("canvas");
    sourceCanvas.width = img.naturalWidth;
    sourceCanvas.height = img.naturalHeight;
    sourceCanvas.getContext("2d").drawImage(img, 0, 0);
    state.sourceDataUrl = sourceCanvas.toDataURL("image/png");
    state.outputImage = null;
    state.outputDataUrl = "";
    state.previewZoom = 1;
    state.previewPan = { x: 0, y: 0 };
    state.maskHistory = [];
    setBrushMode(false);
    resizeMaskStore(img.naturalWidth, img.naturalHeight);
    clearMask();
    els.imageMeta.textContent = `${img.naturalWidth} x ${img.naturalHeight}`;
    els.outputMeta.textContent = "-";
    els.dropZone.classList.add("hidden");
    drawPreview();
    setStatus(`${name} 已载入`);
    setBusy(false);
  };
  img.src = dataUrl;
}

function drawPreview() {
  const image = state.outputImage || state.sourceImage;
  if (!state.sourceImage || !image) return;
  const rect = els.compareFrame.getBoundingClientRect();
  const padding = 24;
  const maxWidth = Math.max(1, Math.floor(rect.width - padding));
  const maxHeight = Math.max(1, Math.floor(rect.height - padding));
  const fitRatio = Math.min(maxWidth / image.naturalWidth, maxHeight / image.naturalHeight, 1);
  const ratio = Math.max(0.05, Math.min(fitRatio * state.previewZoom, 4));
  const width = Math.max(1, Math.round(image.naturalWidth * ratio));
  const height = Math.max(1, Math.round(image.naturalHeight * ratio));
  state.previewPan = constrainPreviewPan(state.previewPan.x, state.previewPan.y, width, height);

  [els.beforeCanvas, els.afterCanvas, els.maskCanvas].forEach((canvas) => {
    canvas.width = width;
    canvas.height = height;
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
  });
  applyPreviewTransform();

  contexts.before.clearRect(0, 0, width, height);
  contexts.before.drawImage(state.sourceImage, 0, 0, width, height);

  contexts.after.clearRect(0, 0, width, height);
  if (state.outputImage) contexts.after.drawImage(state.outputImage, 0, 0, width, height);

  redrawMaskPreview();
}

function applyPreviewTransform() {
  const transform = `translate(calc(-50% + ${state.previewPan.x}px), calc(-50% + ${state.previewPan.y}px))`;
  [els.beforeCanvas, els.afterCanvas, els.maskCanvas].forEach((canvas) => {
    canvas.style.transform = transform;
  });
}

function constrainPreviewPan(x, y, width = els.beforeCanvas.width, height = els.beforeCanvas.height) {
  const rect = els.compareFrame.getBoundingClientRect();
  const viewportWidth = Math.max(1, rect.width - 24);
  const viewportHeight = Math.max(1, rect.height - 24);
  const maxX = Math.max(0, (width - viewportWidth) / 2);
  const maxY = Math.max(0, (height - viewportHeight) / 2);
  return {
    x: clampNumber(x, -maxX, maxX),
    y: clampNumber(y, -maxY, maxY),
  };
}

function startPreviewPan(event) {
  if (state.brushActive || !state.sourceImage || event.button !== 0) return;
  event.preventDefault();
  state.previewDrag = {
    pointerId: event.pointerId,
    startX: event.clientX,
    startY: event.clientY,
    panX: state.previewPan.x,
    panY: state.previewPan.y,
  };
  els.compareFrame.setPointerCapture(event.pointerId);
}

function movePreviewPan(event) {
  if (!state.previewDrag || state.previewDrag.pointerId !== event.pointerId) return;
  event.preventDefault();
  const nextX = state.previewDrag.panX + event.clientX - state.previewDrag.startX;
  const nextY = state.previewDrag.panY + event.clientY - state.previewDrag.startY;
  state.previewPan = constrainPreviewPan(nextX, nextY);
  applyPreviewTransform();
}

function endPreviewPan(event) {
  if (!state.previewDrag || state.previewDrag.pointerId !== event.pointerId) return;
  state.previewDrag = null;
  try {
    els.compareFrame.releasePointerCapture(event.pointerId);
  } catch {}
}

function handlePreviewWheel(event) {
  if (!state.sourceImage) return;
  event.preventDefault();
  const factor = event.deltaY < 0 ? 1.12 : 1 / 1.12;
  state.previewZoom = clampNumber(state.previewZoom * factor, 0.35, 6);
  drawPreview();
}

function setBrushMode(active, tool = "paint") {
  state.brushActive = Boolean(active);
  state.brushTool = tool;
  els.brushButton.classList.toggle("primary", state.brushActive && tool === "paint");
  els.eraseButton.classList.toggle("primary", state.brushActive && tool === "erase");
  els.brushButton.setAttribute("aria-pressed", String(state.brushActive && tool === "paint"));
  els.eraseButton.setAttribute("aria-pressed", String(state.brushActive && tool === "erase"));
  els.compareFrame.classList.toggle("brush-active", state.brushActive);
  if (active) {
    els.showMask.checked = true;
    setCompare(100);
    redrawMaskPreview();
  }
}

function startPaint(event) {
  if (state.busy || event.button !== 0 || !state.brushActive || !state.sourceImage || state.mode !== "inpaint") return;
  event.preventDefault();
  saveMaskHistory();
  state.lastPaintPoint = null;
  state.painting = true;
  els.maskCanvas.setPointerCapture(event.pointerId);
  paint(event);
}

function paint(event) {
  if (!state.painting || !state.brushActive || state.mode !== "inpaint") return;
  const point = getCanvasPoint(event);
  if (!point) return;
  const scaleX = state.maskStore.width / els.maskCanvas.width;
  const scaleY = state.maskStore.height / els.maskCanvas.height;
  const current = { x: point.x * scaleX, y: point.y * scaleY };
  drawBrush(contexts.maskStore, current, state.lastPaintPoint, Number(els.brushSize.value));
  state.lastPaintPoint = current;
  state.hasMask = true;
  redrawMaskPreview();
}

function stopPaint(event) {
  if (!state.painting) return;
  state.painting = false;
  state.lastPaintPoint = null;
  updateMaskContent();
  redrawMaskPreview();
  try {
    els.maskCanvas.releasePointerCapture(event.pointerId);
  } catch {}
}

function drawBrush(ctx, point, previous, diameter) {
  ctx.save();
  ctx.globalCompositeOperation = state.brushTool === "erase" ? "destination-out" : "source-over";
  ctx.fillStyle = "white";
  ctx.strokeStyle = "white";
  ctx.lineWidth = diameter;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.arc(point.x, point.y, diameter / 2, 0, Math.PI * 2);
  ctx.fill();
  if (previous) {
    ctx.beginPath();
    ctx.moveTo(previous.x, previous.y);
    ctx.lineTo(point.x, point.y);
    ctx.stroke();
  }
  ctx.restore();
}

function getCanvasPoint(event) {
  const rect = els.maskCanvas.getBoundingClientRect();
  const x = ((event.clientX - rect.left) / rect.width) * els.maskCanvas.width;
  const y = ((event.clientY - rect.top) / rect.height) * els.maskCanvas.height;
  if (x < 0 || y < 0 || x > els.maskCanvas.width || y > els.maskCanvas.height) return null;
  return { x, y };
}

function redrawMaskPreview() {
  contexts.mask.clearRect(0, 0, els.maskCanvas.width, els.maskCanvas.height);
  if (!els.showMask.checked || state.mode !== "inpaint" || !state.hasMask || !state.maskStore.width) return;
  contexts.mask.save();
  contexts.mask.drawImage(state.maskStore, 0, 0, els.maskCanvas.width, els.maskCanvas.height);
  contexts.mask.globalCompositeOperation = "source-in";
  contexts.mask.fillStyle = "rgba(225, 48, 86, 0.5)";
  contexts.mask.fillRect(0, 0, els.maskCanvas.width, els.maskCanvas.height);
  contexts.mask.restore();
}

function clearMask() {
  contexts.mask.clearRect(0, 0, els.maskCanvas.width, els.maskCanvas.height);
  contexts.maskStore.clearRect(0, 0, state.maskStore.width, state.maskStore.height);
  state.hasMask = false;
}

function resizeMaskStore(width, height) {
  if (state.maskStore.width !== width || state.maskStore.height !== height) {
    state.maskStore.width = width;
    state.maskStore.height = height;
    contexts.maskStore.clearRect(0, 0, width, height);
  }
}

async function runSuperResolution() {
  if (state.busy) return;
  if (!state.sourceImage) {
    setStatus("先上传一张图片");
    return;
  }
  setBusy(true);
  setStatus("正在进行高清恢复...");
  try {
    const result = await postJson("/api/superres", {
      image: state.sourceDataUrl,
      srModel: els.srModel.value,
      scale: Number(getActiveScale()),
      denoise: Number(els.denoise.value),
      sharpness: Number(els.sharpness.value),
      faceEnhance: Number(els.faceStrength.value) > 0,
      faceStrength: Number(els.faceStrength.value),
      faceModel: els.srModel.value === "swinir" ? "none" : els.faceModel.value,
      restoreStrength: Number(els.restoreStrength.value),
    });
    await setOutputImage(result.image);
    els.outputMeta.textContent = `${result.width} x ${result.height} (${result.engine || "unknown"})`;
    setStatus(`高清恢复完成：${result.engine || "unknown"}`);
  } catch (error) {
    setStatus(`高清恢复失败：${error.message}`);
  } finally {
    setBusy(false);
  }
}

async function runInpaint() {
  if (state.busy) return;
  if (!state.sourceImage) {
    setStatus("先上传一张图片");
    return;
  }
  if (!els.rightsCheck.checked) {
    setStatus("请先确认图片权利状态");
    return;
  }
  if (!state.hasMask) {
    setStatus("请先手动标记或自动标记需要去除的区域");
    return;
  }
  setBusy(true);
  setBrushMode(false);
  setStatus("正在局部去水印...");
  try {
    const result = await postJson("/api/inpaint", {
      image: state.sourceDataUrl,
      mask: state.maskStore.toDataURL("image/png"),
      prompt: els.prompt.value,
      negativePrompt: "watermark, text artifacts, logo, blurry, distorted",
      steps: Number(els.steps.value),
      strength: 0.82,
      guidance: 7.0,
      method: els.inpaintMethod.value,
      rightsConfirmed: true,
    });
    await setOutputImage(result.image);
    els.showMask.checked = false;
    contexts.mask.clearRect(0, 0, els.maskCanvas.width, els.maskCanvas.height);
    setCompare(0);
    els.outputMeta.textContent = `${result.width} x ${result.height}`;
    setStatus(`去水印完成：${result.engine || "unknown"}`);
  } catch (error) {
    setStatus(`去水印失败：${error.message}`);
  } finally {
    setBusy(false);
  }
}

async function autoMarkWatermarks() {
  if (state.busy) return;
  if (!state.sourceImage) {
    setStatus("先上传一张图片");
    return;
  }
  setBusy(true);
  setStatus("正在查找重复水印...");
  try {
    const result = await postJson("/api/watermark-mask", {
      image: state.sourceDataUrl,
      margin: Number(els.watermarkMargin.value),
      preserveText: els.inpaintMethod.value !== "unmix" && els.preserveText.checked,
    });
    if (result.regions === 0) {
      setStatus(result.message);
      return;
    }
    const mask = await loadImageElement(result.mask);
    saveMaskHistory();
    contexts.maskStore.clearRect(0, 0, state.maskStore.width, state.maskStore.height);
    contexts.maskStore.drawImage(mask, 0, 0);
    const pixels = contexts.maskStore.getImageData(0, 0, state.maskStore.width, state.maskStore.height);
    for (let i = 0; i < pixels.data.length; i += 4) {
      const selected = pixels.data[i] > 16;
      pixels.data[i] = pixels.data[i + 1] = pixels.data[i + 2] = 255;
      pixels.data[i + 3] = selected ? 255 : 0;
    }
    contexts.maskStore.putImageData(pixels, 0, 0);
    state.hasMask = true;
    els.showMask.checked = true;
    setCompare(100);
    redrawMaskPreview();
    setStatus(result.message);
  } catch (error) {
    setStatus(`水印识别失败：${error.message}`);
  } finally {
    setBusy(false);
  }
}

function saveMaskHistory() {
  if (!state.sourceImage) return;
  state.maskHistory.push(state.maskStore.toDataURL("image/png"));
  if (state.maskHistory.length > 6) state.maskHistory.shift();
  els.undoMaskButton.disabled = false;
}

async function undoMask() {
  if (state.busy || !state.maskHistory.length) return;
  setBusy(true);
  try {
    const previous = await loadImageElement(state.maskHistory.pop());
    contexts.maskStore.clearRect(0, 0, state.maskStore.width, state.maskStore.height);
    contexts.maskStore.drawImage(previous, 0, 0);
    els.showMask.checked = true;
    updateMaskContent();
    redrawMaskPreview();
  } finally {
    setBusy(false);
  }
}

function updateMaskContent() {
  const pixels = contexts.maskStore.getImageData(0, 0, state.maskStore.width, state.maskStore.height).data;
  state.hasMask = false;
  for (let i = 3; i < pixels.length; i += 4) {
    if (pixels[i] > 16) { state.hasMask = true; break; }
  }
}

function setBusy(busy) {
  state.busy = busy;
  document.querySelectorAll("button, input, select, textarea").forEach((node) => { node.disabled = busy; });
  els.undoMaskButton.disabled = busy || !state.maskHistory.length;
  updateSuperresControls();
  els.compareFrame.setAttribute("aria-busy", String(busy));
}

function updateSuperresControls() {
  const fidelityMode = els.srModel.value === "swinir";
  if (fidelityMode && Number(getActiveScale()) > 2) selectScale("2");
  if (fidelityMode) els.faceModel.value = "none";
  els.scaleButtons.forEach((button) => {
    button.disabled = state.busy || (fidelityMode && Number(button.dataset.scale) > 2);
  });
  els.faceModel.disabled = state.busy || fidelityMode;
  els.faceStrength.disabled = els.faceModel.disabled || els.faceModel.value === "none";
}

function updateInpaintMethod() {
  els.diffusionControls.hidden = els.inpaintMethod.value !== "sd15";
  els.preserveText.closest("label").hidden = els.inpaintMethod.value === "unmix";
  if (state.sourceImage) setStatus("去除方式已更改，请重新识别并检查水印标记");
}

async function setOutputImage(dataUrl) {
  const image = await loadImageElement(dataUrl);
  state.outputImage = image;
  state.outputDataUrl = dataUrl;
  state.outputCanvas.width = image.naturalWidth;
  state.outputCanvas.height = image.naturalHeight;
  contexts.output.clearRect(0, 0, state.outputCanvas.width, state.outputCanvas.height);
  contexts.output.drawImage(image, 0, 0);
  drawPreview();
}

function downloadImage() {
  if (!state.outputImage) {
    setStatus("先处理一张图片");
    return;
  }
  const mime = els.formatSelect.value;
  const quality = Number(els.quality.value) / 100;
  state.outputCanvas.toBlob((blob) => {
    if (!blob) {
      setStatus("导出失败");
      return;
    }
    const ext = mime.split("/")[1].replace("jpeg", "jpg");
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = `picture-ai-output.${ext}`;
    link.click();
    URL.revokeObjectURL(link.href);
    setStatus("已导出图片");
  }, mime, quality);
}

async function detectModelStatus() {
  try {
    const response = await fetch("/api/status");
    const data = await response.json();
    const models = data.models || {};
    if (models.swinir === false) {
      els.srModel.querySelector('option[value="swinir"]').disabled = true;
      if (els.srModel.value === "swinir") els.srModel.value = "realesrgan";
      updateSuperresControls();
    }
    els.modelStatus.textContent = models.cuda
      ? `已检测到 CUDA / ${models.device} / ${models.vramGb} GB`
      : "未检测到 CUDA，当前将使用 CPU fallback";
  } catch (error) {
    els.modelStatus.textContent = `模型状态读取失败：${error.message}`;
  }
}

async function postJson(url, payload) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.error || `HTTP ${response.status}`);
  }
  return data;
}

function loadImageElement(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("图片解码失败"));
    img.src = src;
  });
}

function clampNumber(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function getActiveScale() {
  return els.scaleButtons.find((button) => button.classList.contains("active"))?.dataset.scale || "2";
}

function selectScale(scale) {
  els.scaleButtons.forEach((button) => button.classList.toggle("active", button.dataset.scale === scale));
}

function resetAll() {
  if (state.busy) return;
  setBrushMode(false);
  state.maskHistory = [];
  setBusy(false);
  state.mode = "superres";
  state.previewZoom = 1;
  state.previewPan = { x: 0, y: 0 };
  state.sourceImage = null;
  state.outputImage = null;
  state.sourceDataUrl = "";
  state.outputDataUrl = "";
  clearMask();
  updateModeControls();
  setCompare(50);
  els.imageMeta.textContent = "未载入";
  els.outputMeta.textContent = "-";
  els.dropZone.classList.remove("hidden");
  contexts.before.clearRect(0, 0, els.beforeCanvas.width, els.beforeCanvas.height);
  contexts.after.clearRect(0, 0, els.afterCanvas.width, els.afterCanvas.height);
  setStatus("已重置");
}

function setStatus(message) {
  els.statusBox.textContent = message;
}

function refreshLucide() {
  if (window.lucide) {
    window.lucide.createIcons({ attrs: { "stroke-width": 2, "aria-hidden": "true" } });
  }
}

init();
