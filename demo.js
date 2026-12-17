// In-browser demo: RF-DETR Seg (garments + masks) -> crop -> DINOv2 type model(s) -> calibration -> abstention.
// Everything runs locally with ONNX Runtime Web; images never leave the device.
(() => {
  const ORT_DIST = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
  const CACHE = "clothing-models-v2";
  const DET_GROUP = ["upper", "upper", "upper", "lower", "lower", "lower", "upper", "dress"]; // detector class -> group
  const COLORS = { upper: [192, 57, 43], lower: [44, 110, 73], dress: [245, 200, 66] };
  const $ = (id) => document.getElementById(id);

  const ui = {
    stage: $("demo-stage"), overlay: $("demo-overlay"), video: $("demo-video"), img: $("demo-img"),
    status: $("demo-status"), results: $("demo-results"), file: $("demo-file"), empty: $("demo-empty"),
  };
  const state = { meta: null, det: null, types: {}, mode: "fast", source: null, running: false, busy: false, stream: null, gen: 0 };

  ort.env.wasm.wasmPaths = ORT_DIST;

  // Every ONNX Runtime call (loading or inference) goes through this one queue, so two loads or two runs never overlap.
  let gate = Promise.resolve();
  function exclusive(fn) { const p = gate.then(fn); gate = p.catch(() => {}); return p; }
  const status = (t) => { ui.status.textContent = t; };

  // ---------- model loading (cached in the browser after the first visit) ----------
  async function fetchModel(file, label) {
    const url = new URL("models/" + file, location.href).href;
    const cache = "caches" in window ? await caches.open(CACHE) : null;
    const hit = cache && (await cache.match(url));
    if (hit) return new Uint8Array(await hit.arrayBuffer());
    const res = await fetch(url);
    if (!res.ok) throw new Error(`${file}: HTTP ${res.status}`);
    const total = +res.headers.get("content-length") || 0;
    const reader = res.body.getReader();
    const parts = [];
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value); got += value.length;
      status(`Downloading ${label}: ${(got / 1e6).toFixed(0)}${total ? " / " + (total / 1e6).toFixed(0) : ""} MB`);
    }
    const buf = new Uint8Array(got);
    let o = 0;
    for (const p of parts) { buf.set(p, o); o += p.length; }
    if (cache) await cache.put(url, new Response(buf)).catch((e) => console.warn("Model not cached:", e)); // private mode / full disk
    return buf;
  }

  // Pick the backend once: WebGPU if the browser has a usable adapter, otherwise CPU (WASM) in a worker so the page stays responsive.
  let useGpu = null;
  async function pickBackend() {
    if (useGpu !== null) return;
    useGpu = !new URLSearchParams(location.search).has("cpu") && !!(await navigator.gpu?.requestAdapter().catch(() => null)); // ?cpu forces CPU
    if (!useGpu) ort.env.wasm.proxy = true;
  }
  async function makeSession(file, label) {
    const bytes = await fetchModel(file, label);
    for (const ep of useGpu ? ["webgpu", "wasm"] : ["wasm"]) {
      try {
        const s = await ort.InferenceSession.create(bytes, { executionProviders: [ep] });
        return { s, ep, file, label };
      } catch (e) { console.warn(ep, "failed:", e); }
    }
    throw new Error("No ONNX Runtime backend could load the model");
  }

  // If a WebGPU run fails (driver/shader issue), rebuild every session on the CPU backend and retry once.
  async function run(h, feeds) {
    try { return await h.s.run(feeds); }
    catch (e) {
      if (h.ep !== "webgpu") throw e;
      console.warn("WebGPU run failed, switching to CPU:", e);
      useGpu = false;
      for (const x of [state.det, ...Object.values(state.types)]) { await x.s.release(); Object.assign(x, await makeSession(x.file, x.label)); }
      return await h.s.run(feeds);
    }
  }

  async function ensureModels() {
    await pickBackend();
    if (!state.meta) state.meta = await (await fetch("models/meta.json")).json();
    const m = state.meta;
    if (!state.det) state.det = await makeSession(m.detector.file, "garment detector");
    for (const [i, mem] of m.modes[state.mode].members.entries()) {
      if (!state.types[mem.file]) {
        state.types[mem.file] = await makeSession(mem.file, `type model ${i + 1}/${m.modes[state.mode].members.length}`);
      }
    }
  }

  // ---------- pixels ----------
  const scratch = document.createElement("canvas");
  const sctx = scratch.getContext("2d", { willReadFrequently: true });

  function toTensor(src, sx, sy, sw, sh, size, out, offset) {
    scratch.width = size; scratch.height = size;
    sctx.drawImage(src, sx, sy, sw, sh, 0, 0, size, size); // stretch, no padding (as in training)
    const px = sctx.getImageData(0, 0, size, size).data, n = size * size, { mean, std } = state.meta;
    for (let i = 0; i < n; i++) {
      out[offset + i] = (px[4 * i] / 255 - mean[0]) / std[0];
      out[offset + n + i] = (px[4 * i + 1] / 255 - mean[1]) / std[1];
      out[offset + 2 * n + i] = (px[4 * i + 2] / 255 - mean[2]) / std[2];
    }
  }

  const dims = (src) => src.videoWidth ? [src.videoWidth, src.videoHeight] : [src.naturalWidth, src.naturalHeight];

  // ---------- pipeline ----------
  async function detect(src, w, h) {
    const d = state.meta.detector, S = d.size, x = new Float32Array(3 * S * S);
    toTensor(src, 0, 0, w, h, S, x, 0);
    const out = await run(state.det, { input: new ort.Tensor("float32", x, [1, 3, S, S]) });
    const boxes = out.dets.data, logits = out.labels.data, masks = out.masks.data;
    const Q = out.labels.dims[1], C = out.labels.dims[2], K = d.classes.length, M = out.masks.dims[2];
    const cand = [];
    for (let q = 0; q < Q; q++) for (let c = 0; c < K; c++) {
      const p = 1 / (1 + Math.exp(-logits[q * C + c]));
      if (p >= d.threshold) cand.push([p, q, c]);
    }
    cand.sort((a, b) => b[0] - a[0]);
    return cand.slice(0, 100).map(([score, q, c]) => {
      const [cx, cy, bw, bh] = boxes.subarray(q * 4, q * 4 + 4);
      const x1 = Math.max(0, Math.floor((cx - bw / 2) * w)), y1 = Math.max(0, Math.floor((cy - bh / 2) * h));
      const x2 = Math.min(w, Math.ceil((cx + bw / 2) * w)), y2 = Math.min(h, Math.ceil((cy + bh / 2) * h));
      return { score, cls: c, box: [x1, y1, x2, y2], mask: masks.subarray(q * M * M, (q + 1) * M * M), M };
    }).filter((g) => g.box[2] - g.box[0] > 1 && g.box[3] - g.box[1] > 1);
  }

  async function classify(src, garments) {
    const mode = state.meta.modes[state.mode], types = state.meta.types, n = garments.length;
    if (!n) return;
    const mean = new Float64Array(n * types.length);
    for (const mem of mode.members) {
      const S = mem.size, x = new Float32Array(n * 3 * S * S);
      garments.forEach((g, i) => { const [x1, y1, x2, y2] = g.box; toTensor(src, x1, y1, x2 - x1, y2 - y1, S, x, i * 3 * S * S); });
      const out = await run(state.types[mem.file], { pixels: new ort.Tensor("float32", x, [n, 3, S, S]) });
      out.probs.data.forEach((v, i) => { mean[i] += v / mode.members.length; });
    }
    garments.forEach((g, i) => {
      g.type = decide(mean.subarray(i * types.length, (i + 1) * types.length), mode);
      // The detector decides the main group; a type answer from another group is shown as the detector class, unsure.
      const dg = DET_GROUP[g.cls];
      if (g.type.group !== dg) g.type = { text: state.meta.detector.classes[g.cls], conf: g.score, group: dg, sure: false };
    });
  }

  // Temperature scaling on log(mean prob), then the calibrated abstain threshold with parent/group fallback.
  function decide(mean, mode) {
    const types = state.meta.types, invT = 1 / mode.temperature;
    let z = 0;
    const p = Array.from(mean, (v) => { const e = Math.pow(Math.max(v, 1e-12), invT); z += e; return e; }).map((e) => e / z);
    const top = p.indexOf(Math.max(...p)), t = types[top];
    if (p[top] >= mode.threshold) return { text: t.name, conf: p[top], group: t.group, sure: true };
    if (t.parent) {
      const sum = p.reduce((s, v, i) => s + (types[i].code === t.parent || types[i].parent === t.parent ? v : 0), 0);
      if (sum >= mode.threshold) return { text: types.find((x) => x.code === t.parent).name, conf: sum, group: t.group, sure: false };
    }
    const g = p.reduce((s, v, i) => s + (types[i].group === t.group ? v : 0), 0);
    return { text: state.meta.groups[t.group], conf: g, group: t.group, sure: false };
  }

  // ---------- drawing ----------
  const mcan = document.createElement("canvas"), mctx = mcan.getContext("2d");

  function draw(garments, w, h) {
    const cv = ui.overlay, ctx = cv.getContext("2d");
    cv.width = w; cv.height = h;
    ctx.clearRect(0, 0, w, h);
    const lw = Math.max(2, Math.round(Math.min(w, h) / 250)), fs = Math.max(13, Math.round(Math.min(w, h) / 32));
    for (const g of garments) {
      const [r, gr, b] = COLORS[g.type.group];
      mcan.width = g.M; mcan.height = g.M;
      const im = mctx.createImageData(g.M, g.M);
      for (let i = 0; i < g.mask.length; i++) if (g.mask[i] > 0) { im.data.set([r, gr, b, 165], 4 * i); }
      mctx.putImageData(im, 0, 0);
      ctx.drawImage(mcan, 0, 0, w, h);
      const [x1, y1, x2, y2] = g.box;
      ctx.strokeStyle = `rgb(${r},${gr},${b})`; ctx.lineWidth = lw; ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      const label = `${g.type.text}${g.type.sure ? "" : "?"} ${(g.type.conf * 100).toFixed(0)}%`;
      ctx.font = `700 ${fs}px Quicksand, sans-serif`;
      const tw = ctx.measureText(label).width + 12, ty = Math.max(0, y1 - fs - 8);
      ctx.fillStyle = `rgb(${r},${gr},${b})`; ctx.fillRect(x1, ty, tw, fs + 8);
      ctx.fillStyle = g.type.group === "dress" ? "#1A1A1A" : "#F5ECD4"; ctx.fillText(label, x1 + 6, ty + fs + 1);
    }
    ui.results.innerHTML = garments.length ? garments.map((g) =>
      `<li class="g-${g.type.group}"><b>${g.type.text}</b> ${(g.type.conf * 100).toFixed(0)}%` +
      `${g.type.sure ? "" : ' <span class="unsure">type uncertain</span>'}<br><small>detected as ${state.meta.detector.classes[g.cls].toLowerCase()} · ${(g.score * 100).toFixed(0)}%</small></li>`).join("")
      : "<li>No garment found.</li>";
  }

  // gen = state.gen when the analysis was requested; Stop/mode change bumps state.gen so stale results are dropped.
  const analyze = (src) => { const gen = state.gen; return exclusive(() => analyzeNow(src, gen)); };
  async function analyzeNow(src, gen) {
    if (gen !== state.gen) return null;
    const [w, h] = dims(src);
    if (!w || !h) return null;
    const t0 = performance.now();
    const garments = await detect(src, w, h);
    await classify(src, garments);
    if (gen !== state.gen) return null;
    draw(garments, w, h);
    return performance.now() - t0;
  }

  // ---------- sources ----------
  function stopAll() {
    state.running = false; state.gen++;
    if (state.stream) { state.stream.getTracks().forEach((t) => t.stop()); state.stream = null; }
    ui.video.pause(); ui.video.removeAttribute("src"); ui.video.srcObject = null; ui.video.load();
    ui.video.hidden = true; ui.img.hidden = true; ui.empty.hidden = false;
    ui.overlay.getContext("2d").clearRect(0, 0, ui.overlay.width, ui.overlay.height);
    ui.results.innerHTML = "";
  }

  async function prepare() {
    try { await exclusive(ensureModels); return true; }
    catch (e) { status("Could not load the models: " + e.message); console.error(e); return false; }
  }

  async function loop() {
    const gen = state.gen;
    let avg = 0;
    while (state.running && gen === state.gen) {
      if (ui.video.readyState >= 2 && !ui.video.paused) {
        try {
          const ms = await analyze(ui.video);
          if (ms != null) {
            avg = avg ? avg * 0.8 + ms * 0.2 : ms;
            status(`${state.meta.modes[state.mode].label} · ${(1000 / avg).toFixed(1)} analyses/s · ${state.det.ep.toUpperCase()}`);
          }
        } catch (e) { status("Analysis failed: " + e.message); console.error(e); state.running = false; }
      }
      await new Promise((r) => requestAnimationFrame(r));
    }
  }

  async function startCamera() {
    stopAll(); select("camera");
    if (!(await prepare())) return;
    try {
      state.stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
    } catch (e) { status("Camera not available: " + e.message); return; }
    ui.video.srcObject = state.stream; ui.video.hidden = false; ui.empty.hidden = true;
    await ui.video.play();
    state.running = true; loop();
  }

  async function openFile(file) {
    stopAll();
    if (!(await prepare())) return;
    const url = URL.createObjectURL(file);
    ui.empty.hidden = true;
    {
      select("photo");
      await new Promise((ok, fail) => { ui.img.onload = ok; ui.img.onerror = () => fail(new Error("Cannot read this image")); ui.img.src = url; });
      ui.img.hidden = false;
      status("Analyzing…");
      try {
        const ms = await analyze(ui.img);
        if (ms != null) status(`${state.meta.modes[state.mode].label} · ${ms.toFixed(0)} ms · ${state.det.ep.toUpperCase()}`);
      } catch (e) { status("Analysis failed: " + e.message); console.error(e); }
    }
  }

  function select(kind) {
    document.querySelectorAll("[data-src]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.src === kind)));
  }

  document.querySelector('[data-src="camera"]').addEventListener("click", startCamera);
  document.querySelector('[data-src="photo"]').addEventListener("click", () => { ui.file.accept = "image/*"; ui.file.click(); });
  document.querySelector('[data-src="stop"]').addEventListener("click", () => { stopAll(); select(null); status("Stopped."); });
  ui.file.addEventListener("change", () => {
    const f = ui.file.files[0]; ui.file.value = "";
    if (f && f.type.startsWith("image/")) openFile(f); else if (f) status("Please choose an image file.");
  });
  document.querySelectorAll('input[name="demo-mode"]').forEach((r) => r.addEventListener("change", async () => {
    state.mode = r.value;
    if (!ui.empty.hidden) {
      const wasRunning = state.running; state.running = false; state.gen++;
      if (!(await prepare())) return;
      if (wasRunning) { state.running = true; loop(); }
      else if (!ui.img.hidden) {
        try { const ms = await analyze(ui.img); if (ms != null) status(`${state.meta.modes[state.mode].label} · ${ms.toFixed(0)} ms · ${state.det.ep.toUpperCase()}`); }
        catch (e) { status("Analysis failed: " + e.message); console.error(e); }
      }
    }
  }));
})();
