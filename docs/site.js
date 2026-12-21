/* SG-SRAN project page. Every number and image comes from docs/data and docs/assets,
   exported from the released IN718 / Ti-6Al-4V models and the paper's tables. */
(() => {
  "use strict";
  const RM = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const el = (tag, attrs = {}, parent) => {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) (k === "text" ? (e.textContent = v) : e.setAttribute(k, v));
    if (parent) parent.appendChild(e);
    return e;
  };
  const NS = "http://www.w3.org/2000/svg";
  const svgEl = (tag, attrs = {}, parent) => {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) (k === "text" ? (e.textContent = v) : e.setAttribute(k, v));
    if (parent) parent.appendChild(e);
    return e;
  };
  const get = (o, path) => path.split(".").reduce((a, k) => (a == null ? a : a[k]), o);
  const onVisible = (node, cb, opts = { threshold: 0.25 }) => {
    if (!node) return;
    const io = new IntersectionObserver((es) => es.forEach((e) => cb(e.isIntersecting, e)), opts);
    io.observe(node);
  };
  const once = (node, cb, t = 0.3) => {
    if (!node) return;
    const io = new IntersectionObserver((es) => {
      if (es.some((e) => e.isIntersecting)) { io.disconnect(); cb(); }
    }, { threshold: t });
    io.observe(node);
  };
  const tween = (ms, fn, done) => {
    if (RM) { fn(1); done && done(); return () => {}; }
    let raf, t0;
    const step = (t) => {
      if (t0 === undefined) t0 = t;
      const k = Math.min(1, (t - t0) / ms);
      fn(1 - Math.pow(1 - k, 3));
      if (k < 1) raf = requestAnimationFrame(step); else done && done();
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  };
  const json = (p) => fetch(p).then((r) => r.json());
  const niceTicks = (lo, hi, n = 5) => {
    const raw = (hi - lo) / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((st) => st >= raw);
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(6));
    return { ticks: out, step };
  };
  const decimals = (step) => Math.max(0, -Math.floor(Math.log10(step) + 1e-9));

  /* ================= compare slider ================= */
  function makeCompare(box) {
    box.innerHTML = "";
    const L = el("img", { class: "c-left", alt: "", draggable: "false" }, box);
    const R = el("img", { class: "c-right", alt: "", draggable: "false" }, box);
    const lb = el("span", { class: "c-label l" }, box);
    const rb = el("span", { class: "c-label r" }, box);
    el("span", { class: "c-handle" }, box);
    box.tabIndex = 0;
    box.setAttribute("role", "slider");
    box.setAttribute("aria-valuemin", "0");
    box.setAttribute("aria-valuemax", "100");
    let pos = 50, stopAuto = null;
    const set = (p) => {
      pos = Math.max(0, Math.min(100, p));
      box.style.setProperty("--pos", pos + "%");
      box.setAttribute("aria-valuenow", Math.round(pos));
    };
    const api = {
      set,
      load(left, right, ll, rl) {
        L.src = left; R.src = right; lb.textContent = ll; rb.textContent = rl;
        L.alt = ll; R.alt = rl;
        box.setAttribute("aria-label", `Compare ${ll} (left) with ${rl} (right)`);
      },
      sweep(from = 95, to = 50, ms = 1800) {
        stopAuto && stopAuto();
        stopAuto = tween(ms, (k) => set(from + (to - from) * k));
      },
    };
    const fromEvent = (e) => {
      const r = box.getBoundingClientRect();
      set(((e.clientX - r.left) / r.width) * 100);
    };
    box.addEventListener("pointerdown", (e) => {
      stopAuto && stopAuto();
      box.setPointerCapture(e.pointerId);
      fromEvent(e);
      const mv = (ev) => fromEvent(ev);
      const up = () => { box.removeEventListener("pointermove", mv); box.removeEventListener("pointerup", up); };
      box.addEventListener("pointermove", mv);
      box.addEventListener("pointerup", up);
    });
    box.addEventListener("keydown", (e) => {
      if (e.key === "ArrowLeft") { set(pos - 5); e.preventDefault(); }
      if (e.key === "ArrowRight") { set(pos + 5); e.preventDefault(); }
    });
    set(50);
    const d = box.dataset;
    if (d.left) api.load(d.left, d.right, d.leftLabel || "", d.rightLabel || "");
    if (d.autosweep !== undefined) once(box, () => api.sweep(97, 50, 3600), 0.5);
    box._compare = api;
    return api;
  }

  /* ================= numbers ================= */
  function fillNumbers(R, S) {
    $$("[data-r]").forEach((n) => {
      const key = n.dataset.r;
      let v;
      if (key === "sym.quat") v = S.avg.quat_mean_error_deg;
      else if (key === "sym.feat") v = S.avg.feature_mean_error_deg;
      else v = get(R, key);
      if (v == null) return;
      if (key.startsWith("sym.")) { n.textContent = (v >= 10 ? v.toFixed(1) : v.toFixed(2)) + "° off"; return; }
      const fix = n.dataset.fix != null ? +n.dataset.fix : 2;
      n.textContent = (n.dataset.sign !== undefined && v > 0 ? "+" : "") + (+v).toFixed(fix);
    });
  }

  /* ================= 3D box (shared by hero and explorer) ================= */
  function createBox(box, stage, meta, opts = {}) {
    const [NX, NZ, NY] = meta.shape_xzy; // slices (depth), rows (height), cols (width)
    const cuts = meta.cuts;
    const fit = opts.fit || 0.62;
    let s = 0.6, W, H, D;
    const sizes = () => {
      const h = stage.clientHeight - (opts.reserve || 0);
      s = Math.min(0.72, (h * fit) / NZ, (stage.clientWidth * (opts.wfit || 0.42)) / NY);
      W = NY * s; H = NZ * s; D = NX * s;
    };
    const mk = (cls) => el("div", { class: "vol-face " + cls }, box);
    const F = {
      gfront: mk("ghost"), gtop: mk("ghost"), gside: mk("ghost"),
      front: mk("front"), top: mk("top"), side: mk("side"),
      ofront: mk("over"), otop: mk("over"), oside: mk("over"),
      plane: mk("plane"), etop: mk("scanedge"), eside: mk("scanedge"),
    };
    const P = (x, z, y) => [y * s - W / 2, z * s - H / 2, D / 2 - x * s];
    const place = (f, o, u, v, w, h) => {
      const n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
      f.style.width = w + "px"; f.style.height = h + "px";
      f.style.transform = `matrix3d(${u[0]},${u[1]},${u[2]},0,${v[0]},${v[1]},${v[2]},0,${n[0]},${n[1]},${n[2]},0,${o[0]},${o[1]},${o[2]},1)`;
      f.style.display = w > 0.5 && h > 0.5 ? "block" : "none";
    };
    const url = (k, name) => `docs/assets/vol/${k}_${name}.webp`;
    const xs3 = (i) => "x" + String(cuts[i]).padStart(3, "0");
    const st = { base: "hr", over: null, sweep: null, overOpacity: 1, cutI: 0, cutX: 0, yaw: -34, pitch: -20, lift: 0 };
    const paint = (f, kind, name, bw, bh, bx, by) => {
      f.style.backgroundImage = `url(${url(kind, name)})`;
      f.style.backgroundSize = `${bw}px ${bh}px`;
      f.style.backgroundPosition = `${bx}px ${by}px`;
    };
    const draw = () => {
      sizes();
      const xs = st.cutX, dEff = (NX - xs) * s;
      const ex = [1, 0, 0], ey = [0, 1, 0], back = [0, 0, -1];
      const front = (f, k) => { place(f, P(xs, 0, 0), ex, ey, W, H); paint(f, k, xs3(st.cutI), W, H, 0, 0); };
      const top = (f, k) => { place(f, P(xs, 0, 0), ex, back, W, dEff); paint(f, k, "top", W, D, 0, -xs * s); };
      const side = (f, k) => { place(f, P(xs, 0, NY), back, ey, dEff, H); paint(f, k, "side", D, H, -xs * s, 0); };
      front(F.front, st.base); top(F.top, st.base); side(F.side, st.base);
      const sw = st.over ? Math.max(xs, Math.min(NX, st.sweep == null ? NX : st.sweep)) : xs;
      const frac = dEff > 0 ? (sw - xs) / (NX - xs) : 0;
      if (st.over && sw > xs) {
        front(F.ofront, st.over); top(F.otop, st.over); side(F.oside, st.over);
        F.otop.style.clipPath = `inset(0 0 ${(1 - frac) * 100}% 0)`;
        F.oside.style.clipPath = `inset(0 ${(1 - frac) * 100}% 0 0)`;
        [F.ofront, F.otop, F.oside].forEach((f) => (f.style.opacity = st.overOpacity));
      } else [F.ofront, F.otop, F.oside].forEach((f) => (f.style.display = "none"));
      if (st.over && st.sweep != null && sw > xs && sw < NX) {
        place(F.plane, P(sw, 0, 0), ex, ey, W, H);
        const o = P(sw, 0, 0), e = 6;
        place(F.etop, [o[0], o[1] - 1.5, o[2] + e / 2], ex, back, W, e);          // laser line across the top face
        const q = P(sw, 0, NY);
        place(F.eside, [q[0] + 1.5, q[1], q[2] + e / 2], back, ey, e, H);       // and down the side face
      } else [F.plane, F.etop, F.eside].forEach((f) => (f.style.display = "none"));
      place(F.gfront, P(0, 0, 0), ex, ey, xs > 0 ? W : 0, H);
      place(F.gtop, P(0, 0, 0), ex, back, W, xs * s);
      place(F.gside, P(0, 0, NY), back, ey, xs * s, H);
      box.style.transform = `translateY(${-H * 0.03 + st.lift}px) rotateX(${st.pitch}deg) rotateY(${st.yaw}deg)`;
    };
    let stopCut = null;
    const api = {
      st, draw, cuts, NX,
      setCut(i, ms = 1400) {
        i = Math.max(0, Math.min(cuts.length - 1, i));
        const from = st.cutX, to = cuts[i];
        st.cutI = i;
        F.front.classList.toggle("glow", !!opts.glowSlice && to === opts.glowSlice);
        stopCut && stopCut();
        return new Promise((res) => {
          if (!ms) { st.cutX = to; draw(); res(); return; }
          stopCut = tween(ms, (k) => { st.cutX = from + (to - from) * k; draw(); }, res);
        });
      },
      preload() {
        for (const k of meta.kinds) { [url(k, "top"), url(k, "side"), ...cuts.map((c, i) => url(k, xs3(i)))].forEach((u) => (new Image().src = u)); }
      },
    };
    window.addEventListener("resize", draw);
    draw();
    return api;
  }

  /* ================= headline animation ================= */
  function hero(root, meta) {
    const B = createBox($(".vol-box", root), root, meta, { fit: 0.66, wfit: 0.5 });
    B.preload();
    const cap = $("[data-hero-cap]", root), capT = $("[data-hero-cap-text]", root);
    const cnt = $("[data-hero-count]", root), bar = $("[data-hero-bar]", root);
    const inset = $("[data-hero-inset]", root), isr = $(".sr", inset), iscan = $(".scan", inset);
    const pauseBtn = $("[data-hero-pause]", root);
    const NX = B.NX, demo = meta.demo_slice;
    const caption = (t, ours) => { capT.textContent = t; cap.classList.toggle("ours", !!ours); };
    const count = (x) => { const n = Math.round(Math.max(0, Math.min(NX, x))); cnt.textContent = n; bar.style.width = (n / NX) * 100 + "%"; };
    let run = 0, paused = RM, visible = true, t0 = performance.now();
    const sleep = (ms, id) => new Promise((r, j) => setTimeout(() => (id === run ? r() : j("stop")), ms));
    const tw = (ms, fn, id) => new Promise((r, j) => tween(ms, (k) => { if (id !== run) return; fn(k); }, () => (id === run ? r() : j("stop"))));
    // gentle orbit while playing
    const orbit = (t) => {
      if (!paused && visible) { const a = (t - t0) / 1000; B.st.yaw = -36 + 9 * Math.sin(a * 0.2); B.st.pitch = -19 + 3 * Math.sin(a * 0.13); B.draw(); }
      requestAnimationFrame(orbit);
    };
    const reset = () => {
      Object.assign(B.st, { base: "lr", over: "sr", sweep: 0, overOpacity: 1 });
      B.setCut(0, 0); count(0); inset.classList.remove("is-on"); isr.style.clipPath = "inset(0 0 100% 0)";
    };
    const loop = async () => {
      const id = ++run;
      try {
        for (;;) {
          reset(); caption("Sparse capture: 1 in 16 points measured", false);
          await sleep(3400, id);
          caption("SG-SRAN super-resolves each slice", true);
          await tw(4500, (k) => { B.st.sweep = demo * k; count(B.st.sweep); B.draw(); }, id);
          caption(`Slice ${demo}: a held-out test slice`, true);
          inset.classList.add("is-on");
          await sleep(1000, id);
          iscan.style.opacity = 1;
          await tw(3200, (k) => { isr.style.clipPath = `inset(0 0 ${(1 - k) * 100}% 0)`; iscan.style.top = k * 100 + "%"; }, id);
          iscan.style.opacity = 0;
          await sleep(2200, id);
          caption("Every slice, the same 2D model", true);
          await tw(7000, (k) => { B.st.sweep = demo + (NX - demo) * k; count(B.st.sweep); B.draw(); }, id);
          B.st.sweep = null; B.draw();
          caption("Full-resolution volume", true);
          await sleep(3000, id);
          inset.classList.remove("is-on");
          caption("Cut inside: reconstructed interior", true);
          await B.setCut(B.cuts.indexOf(299) >= 0 ? B.cuts.indexOf(299) : 7, 2800);
          await sleep(3400, id);
          await B.setCut(0, 1800);
          caption("Sparse capture: 1 in 16 points measured", false);
          await tw(1800, (k) => { B.st.overOpacity = 1 - k; B.draw(); }, id);
        }
      } catch (e) { /* stopped */ }
    };
    const showStatic = () => { Object.assign(B.st, { base: "sr", over: null, sweep: null }); B.setCut(0, 0); count(NX); caption("Full-resolution volume from the coarse scan", true); inset.classList.add("is-on"); isr.style.clipPath = "inset(0 0 0 0)"; };
    pauseBtn.addEventListener("click", () => {
      paused = !paused; pauseBtn.textContent = paused ? "Play" : "Pause";
      if (paused) { run++; } else { t0 = performance.now(); loop(); }
    });
    onVisible(root, (vis) => {
      visible = vis;
      if (!vis) run++;
      else if (!paused) loop();
    }, { threshold: 0.15 });
    if (RM) { pauseBtn.textContent = "Play"; showStatic(); }
    requestAnimationFrame(orbit);
  }

  /* ================= explorer ================= */
  function volume(root, meta) {
    const stage = $(".volume-3d", root);
    const B = createBox($(".vol-box", root), stage, meta, { reserve: 64, glowSlice: meta.demo_slice });
    const cuts = meta.cuts, demoIdx = cuts.indexOf(meta.demo_slice);
    once(root, () => B.preload(), 0.01);
    const kindBtns = $$("[data-kind]", root);
    const setKind = (k) => { B.st.base = k; kindBtns.forEach((b) => b.classList.toggle("is-on", b.dataset.kind === k)); B.draw(); };
    const range = $("[data-cut]", root), out = $("[data-cut-out]", root);
    range.max = cuts.length - 1;
    const setCut = (i, ms) => { range.value = i; out.textContent = cuts[i]; return B.setCut(i, ms); };
    kindBtns.forEach((b) => b.addEventListener("click", () => { pause(); setKind(b.dataset.kind); }));
    range.addEventListener("input", () => { pause(); setCut(+range.value); });
    let drag = null;
    stage.addEventListener("pointerdown", (e) => {
      if (e.target.closest(".vol-hud")) return;
      drag = { x: e.clientX, y: e.clientY, yaw: B.st.yaw, pitch: B.st.pitch };
      stage.setPointerCapture(e.pointerId); pause();
    });
    stage.addEventListener("pointermove", (e) => {
      if (!drag) return;
      B.st.yaw = Math.max(-80, Math.min(-4, drag.yaw + (e.clientX - drag.x) * 0.35));
      B.st.pitch = Math.max(-60, Math.min(-4, drag.pitch - (e.clientY - drag.y) * 0.3));
      B.draw();
    });
    stage.addEventListener("pointerup", () => (drag = null));
    const steps = $$("[data-vol-steps] li", root), panel = $(".slice-panel", root);
    const cmp = $(".slice-panel [data-compare]", root)._compare;
    let step = -1, timer = null, playing = !RM, inView = false;
    const playBtn = $("[data-vol-play]", root);
    const go = (i) => {
      step = (i + steps.length) % steps.length;
      steps.forEach((li, k) => li.classList.toggle("is-on", k === step));
      panel.classList.toggle("is-on", step >= 2);
      if (step === 0) { setKind("hr"); setCut(0); }
      if (step === 1) { setKind("lr"); setCut(0); }
      if (step === 2) { setKind("lr"); setCut(demoIdx); cmp.set(100); }
      if (step === 3) { setKind("lr"); setCut(demoIdx, 0); cmp.set(100); setTimeout(() => cmp.sweep(100, 0, 4200), 600); }
      if (step === 4) {
        setKind("sr"); cmp.set(0);
        if (!RM) {
          let k = 0;
          const seq = [...cuts.keys()].filter((i) => i > demoIdx).concat([demoIdx]);
          const walk = () => { if (step !== 4 || k >= seq.length) return; setCut(seq[k++]); setTimeout(walk, 1100); };
          walk();
        }
      }
      schedule();
    };
    const DWELL = [7000, 7500, 6500, 9000, 14000];
    const schedule = () => { clearTimeout(timer); if (playing && inView) timer = setTimeout(() => go(step + 1), DWELL[step] || 5000); };
    const pause = () => { playing = false; playBtn.textContent = "Play"; clearTimeout(timer); };
    playBtn.addEventListener("click", () => { playing = !playing; playBtn.textContent = playing ? "Pause" : "Play"; if (playing) go(step + 1); else clearTimeout(timer); });
    $("[data-vol-next]", root).addEventListener("click", () => { pause(); go(step + 1); });
    $("[data-vol-prev]", root).addEventListener("click", () => { pause(); go(step - 1); });
    steps.forEach((li, k) => li.addEventListener("click", () => { pause(); go(k); }));
    onVisible(root, (vis) => { inView = vis; if (vis && step < 0) go(0); else schedule(); }, { threshold: 0.35 });
    if (!playing) playBtn.textContent = "Play";
  }

  /* ================= symmetry demo ================= */
  function symmetry(root, S) {
    const cv = $("canvas", root), ctx = cv.getContext("2d");
    const qb = $("[data-qbars]", root), fb = $("[data-fbars]", root), cnt = $("[data-symcount]", root);
    const mk = (host, n) => Array.from({ length: n }, () => el("i", {}, host));
    const qBars = mk(qb, 4), fBars = mk(fb, S.features[0].length);
    const fMax = Math.max(...S.features[0].map(Math.abs));
    const setBars = (bars, vals, scale) => bars.forEach((b, i) => {
      const v = vals[i] / scale;
      b.style.height = Math.max(2, Math.abs(v) * 100) + "%";
      b.classList.toggle("neg", v < 0);
    });
    const qmul = (a, b) => [
      a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
      a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
      a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
      a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ];
    const conj = (q) => [q[0], -q[1], -q[2], -q[3]];
    const slerp = (a, b, t) => {
      let d = a.reduce((s, v, i) => s + v * b[i], 0);
      if (d < 0) { b = b.map((v) => -v); d = -d; }
      if (d > 0.9995) { const r = a.map((v, i) => v + (b[i] - v) * t); const n = Math.hypot(...r); return r.map((v) => v / n); }
      const th = Math.acos(d), s0 = Math.sin((1 - t) * th) / Math.sin(th), s1 = Math.sin(t * th) / Math.sin(th);
      return a.map((v, i) => v * s0 + b[i] * s1);
    };
    const mat = ([w, x, y, z]) => [
      [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ];
    // quaternion q_k = g_k * q0 describes the same crystal; draw the crystal frame R(q)^T so every copy looks identical,
    // and animate the symmetry operation g_k being applied about the crystal axes.
    const V = [-1, 1].flatMap((a) => [-1, 1].flatMap((b) => [-1, 1].map((c) => [a, b, c])));
    const F = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]];
    const view = mat([Math.cos(0.35), Math.sin(0.35), 0, 0]);
    const tilt = mat([Math.cos(-0.3), 0, Math.sin(-0.3), 0]);
    const mm = (A, B) => A.map((r) => [0, 1, 2].map((j) => r[0] * B[0][j] + r[1] * B[1][j] + r[2] * B[2][j]));
    const drawCube = (q) => {
      const R = mm(mm(view, tilt), mat(q));
      const pts = V.map((v) => R.map((r) => r[0] * v[0] + r[1] * v[1] + r[2] * v[2]));
      const c = cv.width / 2, sc = cv.width * 0.21;
      ctx.clearRect(0, 0, cv.width, cv.height);
      const fs = F.map((f) => ({ f, z: f.reduce((a, i) => a + pts[i][2], 0) / 4 }))
        .sort((a, b) => a.z - b.z);
      for (const { f } of fs) {
        const [a, b, d] = [pts[f[0]], pts[f[1]], pts[f[3]]];
        const u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], v = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
        const nz = u[0] * v[1] - u[1] * v[0];
        if (nz <= 0) continue;
        const nrm = Math.hypot(u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], nz);
        const light = 0.45 + 0.55 * (nz / nrm);
        ctx.beginPath();
        f.forEach((i, k) => (k ? ctx.lineTo : ctx.moveTo).call(ctx, c + pts[i][0] * sc, c - pts[i][1] * sc));
        ctx.closePath();
        const g = Math.round(70 + 150 * light);
        ctx.fillStyle = `rgba(${g},${g + 6},${g + 4},0.97)`;
        ctx.fill();
        ctx.strokeStyle = "#0b1311"; ctx.lineWidth = 2.5; ctx.stroke();
      }
    };
    const Q = S.quats, n = Q.length;
    let k = 0;
    const show = (i) => {
      setBars(qBars, Q[i], 1);
      setBars(fBars, S.features[i], fMax);
      cnt.textContent = `symmetry copy ${i + 1} of ${n}`;
    };
    // crystal frame as seen in the sample: rotation by conj(q_k) * q_0 ... all equal to the same physical frame
    const frame = (i) => qmul(conj(Q[i]), Q[0]);
    let cur = [1, 0, 0, 0];
    drawCube(cur); show(0);
    let running = false, timer = null;
    const next = () => {
      const j = (k + 1) % n;
      const g = qmul(Q[j], conj(Q[k])); // symmetry operation taking copy k to copy j
      const start = cur, end = qmul(cur, g);
      tween(1500, (t) => drawCube(slerp(start, end, t)), () => { cur = end; });
      setTimeout(() => show(j), 750);
      k = j;
      if (running) timer = setTimeout(next, 3400);
    };
    onVisible(root, (vis) => {
      if (vis && !running && !RM) { running = true; timer = setTimeout(next, 600); }
      if (!vis) { running = false; clearTimeout(timer); }
    });
    if (RM) show(0);
    void frame;
  }

  /* ================= boundary profile ================= */
  function profile(root, B) {
    $$("canvas[data-strip]", root).forEach((c) => {
      const rgb = B[c.dataset.strip];
      c.width = rgb.length; c.height = 1;
      const ctx = c.getContext("2d"), img = ctx.createImageData(rgb.length, 1);
      rgb.forEach((p, i) => { img.data.set([p[0], p[1], p[2], 255], i * 4); });
      ctx.putImageData(img, 0, 0);
    });
    const svg = $("svg", root);
    const Wd = 520, Hd = 180, l = 34, b = 22, t = 8;
    const ymax = 60, N = B.bicubic.length;
    const X = (i) => l + (i / (N - 1)) * (Wd - l - 4), Y = (v) => t + (1 - Math.min(v, ymax) / ymax) * (Hd - t - b);
    [0, 20, 40, 60].forEach((v) => {
      svgEl("line", { x1: l, x2: Wd - 4, y1: Y(v), y2: Y(v), stroke: "#1b2925" }, svg);
      svgEl("text", { x: l - 6, y: Y(v) + 4, "text-anchor": "end", "font-size": 11, fill: "#66776f", text: v + "°" }, svg);
    });
    svgEl("text", { x: l, y: Hd - 4, "font-size": 11, fill: "#66776f", text: "error along the row (misorientation to measured)" }, svg);
    const line = (vals, color) => {
      const p = svgEl("polyline", { points: vals.map((v, i) => `${X(i)},${Y(v)}`).join(" "), fill: "none", stroke: color, "stroke-width": 2, "stroke-linejoin": "round" }, svg);
      const L = p.getTotalLength ? p.getTotalLength() : 2000;
      p.style.strokeDasharray = L; p.style.strokeDashoffset = RM ? 0 : L;
      return { p, L };
    };
    const a = line(B.bicubic, "#7fa7c9"), c = line(B.sgsran, "#f2994a");
    c.p.style.filter = "drop-shadow(0 0 4px rgba(242,153,74,.6))";
    const mean = (v) => v.reduce((x, y) => x + y, 0) / v.length;
    const lg = $(".legend", root);
    if (lg) lg.innerHTML = `<span class="sw sw-bic"></span>Bicubic, row mean ${mean(B.bicubic).toFixed(1)}° <span class="sw sw-ours"></span>SG-SRAN, row mean ${mean(B.sgsran).toFixed(1)}°`;
    once(root, () => {
      tween(1600, (k) => { a.p.style.strokeDashoffset = a.L * (1 - k); });
      setTimeout(() => tween(1600, (k) => { c.p.style.strokeDashoffset = c.L * (1 - k); }), 500);
    }, 0.4);
  }

  /* ================= scrollytelling ================= */
  function scrolly(root, R, RT) {
    const layers = Object.fromEntries($$("[data-layer]", root).map((i) => [i.dataset.layer, i]));
    const label = $("[data-stage-label]", root), region = $("[data-region]", root), win = $("[data-win]", root);
    const ins = $("[data-inspector]", root), note = $("[data-ins-note]", root);
    const cW = $("[data-ins-win]", root).getContext("2d"), cR = $("[data-ins-route]", root).getContext("2d");
    const [i0, j0, nh, nw] = RT.region_lr;
    const pct = (v) => (v / 64) * 100 + "%";
    Object.assign(region.style, { left: pct(j0), top: pct(i0), width: pct(nw), height: pct(nh) });
    Object.assign(win.style, { width: pct(5), height: pct(5) });
    const cell = (i, j) => RT.cells[(i - i0) * nw + (j - j0)];
    const PAL = ["#ffffff", "#f2994a", "#7fa7c9", "#b9d36b", "#c98be0", "#ffd65c"];
    const lrRGB = (i, j) => { const p = RT.lr_rgb[Math.max(0, Math.min(63, i))][Math.max(0, Math.min(63, j))]; return `rgb(${p[0]},${p[1]},${p[2]})`; };
    const inspect = (i, j) => {
      const c = cell(i, j);
      if (!c) return;
      Object.assign(win.style, { left: pct(j - 2), top: pct(i - 2) });
      // window
      cW.clearRect(0, 0, 150, 150);
      const slotColor = {};
      c.members.forEach((s, t) => {
        const di = Math.floor(t / 5), dj = t % 5;
        const col = lrRGB(i + di - 2, j + dj - 2);
        if (s >= 0 && !(s in slotColor)) slotColor[s] = col;
        cW.fillStyle = col; cW.fillRect(dj * 30 + 3, di * 30 + 3, 24, 24);
        cW.strokeStyle = s >= 0 ? PAL[s % 6] : "#333"; cW.lineWidth = 3; cW.strokeRect(dj * 30 + 2.5, di * 30 + 2.5, 25, 25);
      });
      cW.strokeStyle = "#f2994a"; cW.lineWidth = 1.5; cW.strokeRect(60.5, 60.5, 29, 29);
      // route
      cR.clearRect(0, 0, 150, 150);
      const counts = {};
      c.owner.forEach((s, t) => {
        const di = Math.floor(t / 4), dj = t % 4;
        counts[s] = (counts[s] || 0) + 1;
        cR.fillStyle = slotColor[s] || "#444"; cR.fillRect(dj * 37 + 2, di * 37 + 2, 33, 33);
        cR.strokeStyle = PAL[s % 6]; cR.lineWidth = 3; cR.strokeRect(dj * 37 + 2.5, di * 37 + 2.5, 32, 32);
      });
      const used = Object.entries(counts).sort((a, b) => b[1] - a[1]).map(([s, n]) => `${n} → slot ${+s + 1}`).join(", ");
      note.textContent = `Coarse pixel (${i}, ${j}): ${c.nslots} slot${c.nslots > 1 ? "s" : ""} in its window; fine pixels ${used}. Outline colour = slot.`;
    };
    const multi = RT.cells.filter((c) => c.nslots > 1 && new Set(c.owner).size > 1);
    let walkI = 0, walkT = null, hovering = false;
    const walk = () => {
      clearTimeout(walkT);
      if (!hovering && multi.length) { const c = multi[walkI++ % multi.length]; inspect(c.i, c.j); }
      if (!RM) walkT = setTimeout(walk, 1400);
    };
    const stage = $("[data-stage]", root);
    const onPoint = (e) => {
      const r = stage.getBoundingClientRect();
      const j = Math.floor(((e.clientX - r.left) / r.width) * 64), i = Math.floor(((e.clientY - r.top) / r.height) * 64);
      if (i >= i0 && i < i0 + nh && j >= j0 && j < j0 + nw) { hovering = true; inspect(i, j); }
    };
    stage.addEventListener("pointermove", (e) => { if (region.classList.contains("is-on")) onPoint(e); });
    stage.addEventListener("pointerdown", (e) => { if (region.classList.contains("is-on")) onPoint(e); });
    stage.addEventListener("pointerleave", () => (hovering = false));

    const SCENES = {
      encode: { seq: [["lr_sparse", "Measured points (1 in 16)"], ["features", "Feature field"]] },
      group: { seq: [["slots", "Slots per 5 × 5 window"]], region: true },
      route: { seq: [["routed", "After routing"]], region: true },
      refine: { seq: [["err_routed", "Error after routing"], ["err_sgsran", "Error after refinement"]] },
      decode: { seq: [["sgsran", "SG-SRAN output"], ["hr", "Measured"]] },
    };
    let cycleT = null, current = null, wipeT = null;
    const scan = el("span", { class: "scanline" }, stage);
    const reveal = (lay) => {
      if (lay === current) return;
      const next = layers[lay], prev = current && layers[current];
      current = lay;
      clearTimeout(wipeT);
      Object.values(layers).forEach((img) => img.classList.remove("wipe"));
      if (RM || !prev) { Object.entries(layers).forEach(([n, img]) => img.classList.toggle("is-on", n === lay)); return; }
      next.classList.add("wipe");
      scan.classList.remove("go"); void scan.offsetWidth; scan.classList.add("go");
      wipeT = setTimeout(() => {
        Object.entries(layers).forEach(([n, img]) => img.classList.toggle("is-on", n === lay));
        next.classList.remove("wipe");
      }, 1900);
    };
    const setScene = (name) => {
      const sc = SCENES[name];
      clearInterval(cycleT);
      let k = 0;
      const show = () => {
        const [lay, txt] = sc.seq[k % sc.seq.length];
        reveal(lay);
        label.textContent = txt;
        k++;
      };
      show();
      if (sc.seq.length > 1 && !RM) cycleT = setInterval(show, 5000);
      region.classList.toggle("is-on", !!sc.region);
      win.classList.toggle("is-on", !!sc.region);
      ins.classList.toggle("is-on", !!sc.region);
      if (sc.region) walk(); else clearTimeout(walkT);
    };
    const items = $$(".scrolly-steps li", root);
    const io = new IntersectionObserver((es) => {
      es.forEach((e) => {
        if (!e.isIntersecting) return;
        items.forEach((li) => li.classList.toggle("is-on", li === e.target));
        setScene(e.target.dataset.scene);
      });
    }, { rootMargin: "-45% 0px -45% 0px" });
    items.forEach((li) => io.observe(li));
    setScene("encode");
    items[0].classList.add("is-on");
    const first = multi[0]; if (first) inspect(first.i, first.j);
  }

  /* ================= results ================= */
  const SLUG = { Nearest: "nearest", Bicubic: "bicubic", Atindama: "atindama", "Q-RBSA": "qrbsa", QEDSR: "qedsr", EDSR: "edsr", RCAN: "rcan", SAN: "san", HAN: "han", "SG-SRAN": "sgsran" };
  function results(R) {
    const gal = $("[data-gallery]"), note = $("[data-gal-note]");
    const cmp = $("[data-gal-compare]")._compare || makeCompare($("[data-gal-compare]"));
    let mat = "in718", view = "ipf", pick = { in718: "RCAN", ti64: "QEDSR" };
    const dir = () => `docs/assets/gallery_${mat}/`;
    const img = (slug) => dir() + (view === "err" && slug !== "lr_sparse" && slug !== "hr" ? "err_" : "") + slug + ".webp";
    const renderFocus = () => {
      const rows = R.gallery[mat].rows, other = pick[mat];
      const o = rows.find((r) => r.method === other);
      if (other === "SG-SRAN" || !o) cmp.load(img("hr"), img("sgsran"), "Measured", "SG-SRAN");
      else cmp.load(img(SLUG[o.method]), img("sgsran"), `${o.method} · ${o.mean_deg.toFixed(2)}°`, `SG-SRAN · ${rows.find((r) => r.method === "SG-SRAN").mean_deg.toFixed(2)}°`);
      $$(".tile", gal).forEach((t) => t.classList.toggle("is-picked", t.dataset.m === other));
    };
    const render = () => {
      gal.innerHTML = "";
      const rows = R.gallery[mat].rows;
      const tiles = [{ method: "Measured points", slug: "lr_sparse", ref: true }, ...rows, { method: "Measured", slug: "hr", ref: true }];
      tiles.forEach((r, k) => {
        const kind = r.method === "SG-SRAN" ? " ours" : r.slug === "lr_sparse" ? " coarse" : r.slug === "hr" ? " meas" : "";
        const t = el("button", { class: "tile" + kind + (r.ref ? " ref" : ""), "data-m": r.method, "aria-label": r.method }, gal);
        el("img", { src: r.slug === "lr_sparse" || r.slug === "hr" ? dir() + r.slug + ".webp" : img(r.slug), alt: r.method, loading: "lazy" }, t);
        const cap = el("span", { class: "t-cap" }, t);
        el("span", { text: r.method }, cap);
        if (r.mean_deg != null) el("b", { text: r.mean_deg.toFixed(2) + "°" }, cap);
        if (!r.ref) t.addEventListener("click", () => { pick[mat] = r.method; renderFocus(); });
        setTimeout(() => t.classList.add("is-shown"), RM ? 0 : 40 * k);
      });
      const sel = R.gallery.ti64_selection;
      note.innerHTML = mat === "in718"
        ? "Errors on this patch (seed-42 models): held-out IN718 slice 104, the slice used throughout this page. Over the full test set RCAN has the lowest mean error (2.52° against 2.57°) and SG-SRAN the lowest median."
        : `Errors on this patch (seed-42 models): the Ti-6Al-4V test patch whose SG-SRAN error is closest to its test-set mean (${sel.sgsran_test_mean_seed42.toFixed(2)}°), so it is typical rather than a best case. SG-SRAN has the lowest mean and median error over the full test set.`;
      renderFocus();
      chart();
    };
    $$("[data-gal-material] button").forEach((b) => b.addEventListener("click", () => {
      mat = b.dataset.v; $$("[data-gal-material] button").forEach((x) => x.classList.toggle("is-on", x === b)); render();
    }));
    $$("[data-gal-view] button").forEach((b) => b.addEventListener("click", () => {
      view = b.dataset.v; $$("[data-gal-view] button").forEach((x) => x.classList.toggle("is-on", x === b)); render();
    }));

    /* ---- scatter chart ---- */
    const svg = $("[data-chart]"), cnote = $("[data-chart-note]");
    let metric = "mean";
    const Wc = 760, Hc = 380, ml = 64, mr = 110, mt = 30, mb = 52;
    const xInterp = ml + 36;
    const lx = (k) => ml + 110 + ((Math.log10(k) - 1) / (Math.log10(30000) - 1)) * (Wc - ml - 110 - mr);
    const groups = {};
    const chart = () => {
      const rows = R.table1[mat];
      const vals = rows.map((r) => r[metric]);
      let lo = Math.min(...vals), hi = Math.max(...vals);
      const pad = (hi - lo) * 0.08; lo -= pad; hi += pad;
      if (metric !== "bf1") lo = Math.max(0, lo);
      const Y = (v) => mt + ((hi - v) / (hi - lo)) * (Hc - mt - mb);
      // axes (rebuilt on each change)
      $$(".axis, .grid, .ref", svg).forEach((n) => n.remove());
      const g = svgEl("g", { class: "grid" }, svg);
      svg.insertBefore(g, svg.firstChild);
      const nt = niceTicks(lo, hi), dp = decimals(nt.step);
      nt.ticks.forEach((v) => {
        svgEl("line", { x1: ml, x2: Wc - mr, y1: Y(v), y2: Y(v) }, g);
        svgEl("text", { x: ml - 8, y: Y(v) + 4, "text-anchor": "end", text: metric === "bf1" ? v.toFixed(Math.max(2, dp)) : v.toFixed(dp) + "°" }, g);
      });
      [10, 100, 1000, 10000].forEach((k) => {
        svgEl("text", { x: lx(k), y: Hc - mb + 20, "text-anchor": "middle", text: k >= 1000 ? k / 1000 + "M" : k + "k" }, g);
        svgEl("line", { x1: lx(k), x2: lx(k), y1: mt, y2: Hc - mb, stroke: "#16221f" }, g);
      });
      svgEl("text", { x: xInterp, y: Hc - mb + 20, "text-anchor": "middle", text: "none" }, g);
      svgEl("text", { x: (ml + Wc) / 2 + 40, y: Hc - 10, "text-anchor": "middle", text: "trainable parameters (log scale)" }, g);
      svgEl("text", { x: xInterp, y: Hc - mb + 34, "text-anchor": "middle", text: "interpolants" }, g);
      svgEl("text", { x: 14, y: mt - 8, text: metric === "bf1" ? "Boundary F1, higher is better" : (metric === "mean" ? "mean" : "median") + " error, lower is better", "font-weight": 700 }, g);
      // dots + labels with simple vertical de-overlap per x-band
      const pts = rows.map((r) => ({ r, x: r.params_k ? lx(r.params_k) : xInterp, y: Y(r[metric]) }));
      // labels: large models go to a right-hand column with leader lines; others are stacked inline per x-cluster
      const colX = Wc - mr + 16;
      pts.forEach((p) => (p.col = (p.r.params_k || 0) >= 1000));
      const sortedX = [...pts].filter((p) => !p.col).sort((a, b) => a.x - b.x), clusters = [pts.filter((p) => p.col)];
      sortedX.forEach((p) => { const c = clusters[clusters.length - 1]; if (c && !c[0].col && p.x - c[c.length - 1].x < 60) c.push(p); else clusters.push([p]); });
      clusters.forEach((c) => {
        if (!c.length) return;
        c.sort((a, b) => a.y - b.y);
        c.forEach((p, i) => { p.ly = Math.max(p.y + 4, i ? c[i - 1].ly + 14 : -1e9); });
        const over = c[c.length - 1].ly - (Hc - mb - 4);
        if (over > 0) c.forEach((p) => (p.ly -= over));
        c.forEach((p, i) => { if (i && p.ly < c[i - 1].ly + 14) p.ly = c[i - 1].ly + 14; });
      });
      pts.forEach((p) => {
        const key = p.r.method;
        let G = groups[key];
        if (!G) {
          G = groups[key] = svgEl("g", { class: p.r.kind === "ours" ? "ours" : "" }, svg);
          const col = p.r.kind === "ours" ? "#f2994a" : p.r.kind === "interp" ? "#6c7c76" : "#7fa7c9";
          G.err = svgEl("line", { stroke: col, "stroke-width": 1.5, opacity: 0.7 }, G);
          G.dot = svgEl("circle", { class: "dot", r: p.r.kind === "ours" ? 8 : 5.5, fill: col, stroke: "#121d1a", "stroke-width": 1.5 }, G);
          if (p.r.kind === "ours") G.dot.style.filter = "drop-shadow(0 0 6px rgba(242,153,74,.8))";
          G.lead = svgEl("polyline", { fill: "none", stroke: "#2d403a", "stroke-width": 1 }, G);
          G.lab = svgEl("text", { class: "lbl", text: key === "SG-SRAN" ? "SG-SRAN (ours)" : key }, G);
          G.dot.style.cx = p.x + "px"; G.dot.style.cy = (Hc - mb) + "px";
        }
        const sd = metric === "mean" && p.r.sd && p.r.kind !== "interp" ? p.r.sd : 0;
        G.err.setAttribute("x1", p.x); G.err.setAttribute("x2", p.x);
        G.err.setAttribute("y1", Y(p.r.mean - sd)); G.err.setAttribute("y2", Y(p.r.mean + sd));
        G.err.style.opacity = sd ? 1 : 0;
        requestAnimationFrame(() => { G.dot.style.cx = p.x + "px"; G.dot.style.cy = p.y + "px"; });
        G.lab.setAttribute("x", p.col ? colX : p.x + 12);
        G.lab.setAttribute("text-anchor", "start");
        G.lead.setAttribute("points", p.col ? `${p.x + 7},${p.y} ${colX - 14},${p.ly - 4} ${colX - 4},${p.ly - 4}` : "");
        G.lab.setAttribute("y", p.ly);
      });
      const ours = rows.find((r) => r.kind === "ours");
      const bestOther = rows.filter((r) => r.kind !== "ours").reduce((a, b) => (metric === "bf1" ? (b[metric] > a[metric] ? b : a) : (b[metric] < a[metric] ? b : a)));
      const rcan = rows.find((r) => r.method === "RCAN");
      cnote.textContent = `${mat === "in718" ? "IN718, 147" : "Ti-6Al-4V, 72"} held-out test patches; learned methods averaged over five training seeds (bars: ±1 s.d. of the mean error). `
        + `SG-SRAN ${metric === "bf1" ? "Boundary F1" : metric + " error"}: ${metric === "bf1" ? ours[metric].toFixed(3) : ours[metric].toFixed(2) + "°"}; best other method: ${bestOther.method} (${metric === "bf1" ? bestOther[metric].toFixed(3) : bestOther[metric].toFixed(2) + "°"}). `
        + `SG-SRAN uses ${Math.round(rcan.params_k / ours.params_k)}× fewer parameters than RCAN.`;
    };
    $$("[data-chart-metric] button").forEach((b) => b.addEventListener("click", () => {
      metric = b.dataset.v; $$("[data-chart-metric] button").forEach((x) => x.classList.toggle("is-on", x === b)); chart();
    }));
    once(svg, () => chart(), 0.2);
    render();

    /* ---- zero-shot ---- */
    const zs = $("[data-zeroshot]");
    Object.values(R.zero_shot).forEach((Z) => {
      const card = el("div", { class: "zs-card" }, zs);
      el("h4", { text: Z.label + ": mean error, lower is better" }, card);
      const mx = Math.max(...Z.rows.map((r) => r.mean));
      const bars = [];
      [...Z.rows].sort((a, b) => a.mean - b.mean).forEach((r) => {
        const row = el("div", { class: "zs-row" + (r.method === "SG-SRAN" ? " ours" : r.method === "Nearest" ? " coarse" : "") }, card);
        el("span", { text: r.method }, row);
        const bw = el("div", {}, row);
        const bar = el("div", { class: "zs-bar" }, bw);
        el("b", { text: r.mean.toFixed(2) + "°" }, row);
        bars.push([bar, (r.mean / mx) * 100]);
      });
      const best = Z.rows.reduce((a, b) => (b.bf1 > a.bf1 ? b : a));
      el("p", { class: "note", text: `Boundary F1: SG-SRAN ${Z.rows.find((r) => r.method === "SG-SRAN").bf1.toFixed(3)}${best.method === "SG-SRAN" ? " (best)" : `, best ${best.method} ${best.bf1.toFixed(3)}`}. Zero-shot models are the seed-42 models; source: paper Table 3.` }, card);
      once(card, () => bars.forEach(([b, w]) => (b.style.width = w + "%")), 0.4);
    });
  }

  /* ================= training-set size ================= */
  function trainSize(R) {
    const svg = $("[data-tschart]"), cap = $("[data-ts-note]");
    const T = R.train_size, T1 = R.table1;
    let mat = "in718";
    const draw = () => {
      svg.innerHTML = "";
      const W = 640, H = 380, ml = 60, mr = 130, mt = 30, mb = 52;
      const ours = mat === "in718" ? T.in718_sgsran : T.ti64_sgsran;
      const rcan = mat === "in718" ? T.in718_rcan : T.ti64_rcan;
      const qedsr = mat === "in718" ? T.in718_qedsr : T.ti64_qedsr;
      const refs = (mat === "in718" ? ["Q-RBSA"] : ["SAN"]).map((m) => T1[mat].find((r) => r.method === m));
      const all = [...ours, ...rcan, ...qedsr].map((r) => r.mean).concat(refs.map((r) => r.mean));
      let lo = Math.min(...all), hi = Math.max(...all); const pad = (hi - lo) * 0.12; lo -= pad; hi += pad;
      const xs = [...ours, ...rcan].map((r) => r.pct);
      const x0 = Math.log10(Math.min(...xs) * 0.8), x1 = Math.log10(Math.max(...xs) * 1.25);
      const X = (n) => ml + ((Math.log10(n) - x0) / (x1 - x0)) * (W - ml - mr);
      const Y = (v) => mt + ((hi - v) / (hi - lo)) * (H - mt - mb);
      const g = svgEl("g", { class: "grid" }, svg);
      const nt = niceTicks(lo, hi), dp = decimals(nt.step);
      nt.ticks.forEach((v) => {
        svgEl("line", { x1: ml, x2: W - mr, y1: Y(v), y2: Y(v) }, g);
        svgEl("text", { x: ml - 8, y: Y(v) + 4, "text-anchor": "end", text: v.toFixed(dp) + "°" }, g);
      });
      [...new Set(xs)].sort((a, b) => a - b).forEach((n) => svgEl("text", { x: X(n), y: H - mb + 18, "text-anchor": "middle", text: n + "%" }, g));
      svgEl("text", { x: (ml + W - mr) / 2, y: H - 12, "text-anchor": "middle", text: "share of the training data used (log scale)" }, g);
      svgEl("text", { x: 12, y: mt - 8, text: "mean error, lower is better", "font-weight": 700 }, g);
      const endLabels = [];
      refs.forEach((r) => {
        const rg = svgEl("g", { class: "ref" }, svg);
        svgEl("line", { x1: ml, x2: W - mr, y1: Y(r.mean), y2: Y(r.mean) }, rg);
        svgEl("text", { x: W - mr + 6, y: Y(r.mean) + 4, text: `${r.method}, all data` }, rg);
      });
      const path = (rows, color, name, dashedFrom) => {
        const sorted = [...rows].sort((a, b) => a.pct - b.pct);
        const p = svgEl("polyline", { class: "ts-line " + (name === "SG-SRAN" ? "ts-ours" : "ts-base"), points: sorted.map((r) => `${X(r.pct)},${Y(r.mean)}`).join(" "), stroke: color }, svg);
        const L = p.getTotalLength ? p.getTotalLength() : 1500;
        p.style.strokeDasharray = L; p.style.strokeDashoffset = RM ? 0 : L;
        sorted.forEach((r) => {
          const extra = r.in_paper === false;
          svgEl("circle", { cx: X(r.pct), cy: Y(r.mean), r: 5.5, fill: extra ? "#121d1a" : color, stroke: color, "stroke-width": 2 }, svg);
        });
        const last = sorted[sorted.length - 1];
        let ly = Y(last.mean) + 4;
        for (const o of endLabels) if (Math.abs(o - ly) < 16) ly = o + (ly >= o ? 16 : -16);
        endLabels.push(ly);
        svgEl("text", { x: X(last.pct) + 10, y: ly, class: "lbl", text: name, style: `fill:${color}` }, svg);
        const first = sorted[0];
        svgEl("text", { x: X(first.pct), y: Y(first.mean) - 12, "text-anchor": "middle", style: `fill:${color};font-weight:700`, text: first.mean.toFixed(2) + "°" }, svg);
        return () => tween(1500, (k) => (p.style.strokeDashoffset = L * (1 - k)));
      };
      const a = path(ours, "#f2994a", "SG-SRAN"), b = path(rcan, "#7fa7c9", "RCAN"), c = path(qedsr, "#c98be0", "QEDSR");
      once(svg, () => { a(); setTimeout(b, 300); setTimeout(c, 600); }, 0.3);
      if (!svg._seen) { svg._seen = true; } else { a(); b(); c(); }
      cap.textContent = mat === "in718"
        ? "IN718, seed 42, every run with the same number of optimizer steps (paper Extended Data Table 6). From all the data to 1%, SG-SRAN's error rises by 0.04°, QEDSR's by 1.0° and RCAN's by 2.2°. Dashed line: Q-RBSA trained on all the data (five-seed mean)."
        : "Ti-6Al-4V, seed 42, equal optimizer steps (paper Extended Data Table 6). From all the data to 1%, SG-SRAN's error rises by 1.1°, QEDSR's by 3.2° and RCAN's by 16°. With 2% of the data SG-SRAN matches QEDSR trained on 50%. Dashed line: SAN trained on all the data (five-seed mean).";
    };
    $$("[data-ts-material] button").forEach((b) => b.addEventListener("click", () => {
      mat = b.dataset.v; $$("[data-ts-material] button").forEach((x) => x.classList.toggle("is-on", x === b)); draw();
    }));
    draw();
  }

  /* ================= use: typed terminal ================= */
  function useFlow() {
    const pre = $("[data-term]"), noteEl = $("[data-use-note]"), copyBtn = $("[data-copy]");
    const TABS = [
      {
        text: [
          ["c", "# one folder per dataset; quaternions are (w, x, y, z), unit norm"],
          ["", "data/IN718_QSR_x4/"],
          ["", "├── dataset_info.json            # symmetry, scale, patch shape"],
          ["", "├── Train/"],
          ["", "│   ├── HR_Data/IN718_QSR_x4_train_hr_x_block_0.npy   (256, 256, 4)"],
          ["", "│   └── LR_Data/IN718_QSR_x4_train_lr_x_block_0.npy   (64, 64, 4)"],
          ["", "├── Val/   (same layout)"],
          ["", "└── Test/  (same layout)"],
          ["c", ""],
          ["c", "# LR is the HR patch with every 4th row and column kept:"],
          ["k", "lr = hr[::4, ::4]"],
        ],
        copy: "lr = hr[::4, ::4]",
        note: "Names follow <dataset>_<split>_<hr|lr>_<axis>_block_<id>.npy. The paper trained IN718 on its full training split, but 1% of it already reaches 2.62°.",
      },
      {
        text: [
          ["c", "# start from the reference config for your crystal symmetry"],
          ["k", "configs/in718_fcc_4x4.json      configs/ti6al4v_hcp_4x4.json"],
          ["", '"symmetry_group": "Oh"          "symmetry_group": "D6h"'],
          ["", '"max_harmonic_l": 4            "max_harmonic_l": 6'],
          ["", '"batch_size": 2                "batch_size": 5'],
          ["c", ""],
          ["c", "# shared by both: the same SG-SRAN configuration"],
          ["", '"window_size": 5,  "cluster_threshold_deg": 5.0,  "kmax_slots": 6,'],
          ["", '"lr_conv1_kernel_size": 3,  "hr_conv1_kernel_size": 3'],
          ["c", ""],
          ["c", "# point it at your data"],
          ["k", '"dataset_root": "data/<your_dataset>"'],
        ],
        copy: "cp configs/in718_fcc_4x4.json experiments/IN718/sgsran_4x4/config_new.json",
        note: "Aliases such as fcc, cubic and m-3m resolve to Oh; hcp and hex resolve to D6h. Everything except the symmetry, harmonic degree and batch size is shared.",
      },
      {
        text: [
          ["k", "$ mkdir -p experiments/IN718/sgsran_4x4"],
          ["k", "$ cp configs/in718_fcc_4x4.json experiments/IN718/sgsran_4x4/config_new.json"],
          ["k", "$ python -m training.train_iso_embedding_ocrp \\"],
          ["", "    --exp_dir experiments/IN718/sgsran_4x4 --config config_new.json --gpu_ids 0"],
          ["k", "$ python -m inference.infer_iso_embedding_sr_attn \\"],
          ["", "    --exp_dir experiments/IN718/sgsran_4x4 --config config_new.json \\"],
          ["", "    --checkpoint best_model.pt --split Test --gpu_ids 0"],
          ["c", ""],
          ["ok", "✓ inference/test/sr_quaternions/*.npy   unit quaternions, (H, W, 4)"],
          ["ok", "✓ inference/test/ipf/*.png              IPF maps"],
          ["ok", "✓ inference/test/summary.json           per-patch records"],
        ],
        copy: [
          "mkdir -p experiments/IN718/sgsran_4x4",
          "cp configs/in718_fcc_4x4.json experiments/IN718/sgsran_4x4/config_new.json",
          "python -m training.train_iso_embedding_ocrp --exp_dir experiments/IN718/sgsran_4x4 --config config_new.json --gpu_ids 0",
          "python -m inference.infer_iso_embedding_sr_attn --exp_dir experiments/IN718/sgsran_4x4 --config config_new.json --checkpoint best_model.pt --split Test --gpu_ids 0",
        ].join("\n"),
        note: "The inference script runs over the dataset's patches. The model itself accepts slices of any size; the 3D volume above was super-resolved one whole slice at a time.",
      },
    ];
    let stop = null, cur = 0;
    const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;");
    const type = (i) => {
      cur = i;
      stop && stop();
      $$("[data-use-tab]").forEach((b) => { b.classList.toggle("is-on", +b.dataset.useTab === i); b.setAttribute("aria-selected", +b.dataset.useTab === i); });
      const lines = TABS[i].text;
      noteEl.textContent = TABS[i].note;
      const full = lines.map(([c, t]) => (c ? `<span class="${c}">${esc(t)}</span>` : esc(t)));
      if (RM) { pre.innerHTML = full.join("\n"); return; }
      const total = lines.reduce((a, [, t]) => a + t.length + 1, 0);
      let shown = 0, raf;
      const tick = () => {
        shown = Math.min(total, shown + 3);
        let left = shown;
        const parts = [];
        for (const [c, t] of lines) {
          if (left <= 0) break;
          const s = t.slice(0, left); left -= t.length + 1;
          parts.push(c ? `<span class="${c}">${esc(s)}</span>` : esc(s));
        }
        pre.innerHTML = parts.join("\n") + (shown < total ? '<span class="cursor"></span>' : "");
        if (shown < total) raf = setTimeout(tick, 16);
      };
      tick();
      stop = () => clearTimeout(raf);
    };
    $$("[data-use-tab]").forEach((b) => b.addEventListener("click", () => type(+b.dataset.useTab)));
    copyBtn.addEventListener("click", async () => {
      try { await navigator.clipboard.writeText(TABS[cur].copy); copyBtn.textContent = "Copied"; } catch (err) { copyBtn.textContent = "Copy failed"; }
      setTimeout(() => (copyBtn.textContent = "Copy"), 1500);
    });
    once($("[data-use]"), () => type(0), 0.3);
    pre.innerHTML = "";
  }

  /* ================= boot ================= */
  document.addEventListener("DOMContentLoaded", async () => {
    $$("[data-compare]").forEach(makeCompare);
    const [R, S, B, RT, VM] = await Promise.all([
      json("docs/data/results.json"), json("docs/data/symmetry.json"), json("docs/data/boundary_profile.json"),
      json("docs/data/routing.json"), json("docs/data/volume.json"),
    ]);
    fillNumbers(R, S);
    hero($("[data-hero]"), VM);
    volume($("[data-volume]"), VM);
    symmetry($("[data-sym]"), S);
    profile($("[data-profile]"), B);
    scrolly($("[data-scrolly]"), R, RT);
    results(R);
    trainSize(R);
    useFlow();
    // reveal on scroll
    const rv = $$(".section-heading, .card, .chart-block, .zs-card, .limit-grid > div, .gal-layout, .data-fig, .data-copy, .use-flow, .volume-stage, .scrolly-visual, .repo-inner");
    rv.forEach((n) => n.classList.add("reveal"));
    const rio = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { e.target.classList.add("in"); rio.unobserve(e.target); } }), { threshold: 0.12 });
    rv.forEach((n) => rio.observe(n));
    // count-up facts
    $$("[data-count]").forEach((n) => once(n, () => {
      const to = +n.dataset.count, suf = n.dataset.suffix || "";
      tween(1400, (k) => (n.textContent = Math.round(to * k) + suf));
    }, 0.6));
    // nav: highlight the section in view
    const links = $$("nav a[href^='#']");
    const nio = new IntersectionObserver((es) => es.forEach((e) => {
      if (e.isIntersecting) links.forEach((a) => a.classList.toggle("is-on", a.getAttribute("href") === "#" + e.target.id));
    }), { rootMargin: "-45% 0px -50% 0px" });
    links.forEach((a) => { const t = $(a.getAttribute("href")); if (t) nio.observe(t); });
  });
})();
