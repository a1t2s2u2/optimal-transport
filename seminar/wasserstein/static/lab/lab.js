// 第4・5章の可視化．3次元の描画は three.js（CDN）を使う．
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

// ---------------------------------------------------------------- 色

function hex(c) {
  return [(c >> 16) / 255, ((c >> 8) & 255) / 255, (c & 255) / 255];
}
function lerpStops(stops, t) {
  t = Math.min(1, Math.max(0, t));
  const s = t * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(s));
  const f = s - i;
  const a = stops[i], b = stops[i + 1];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}
const DIV = [0x2c5aa0, 0x8fb0d8, 0xf7f7f2, 0xe39a8f, 0xb2302e].map(hex);
const SEQ = [0xf7f4e8, 0xe9b44c, 0xb2302e, 0x4a1338].map(hex);
const diverging = (v) => lerpStops(DIV, (v + 1) / 2); // v ∈ [-1, 1]
const sequential = (v) => lerpStops(SEQ, v); // v ∈ [0, 1]
const DIGIT = [
  "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
  "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
];
const fmt = (x, d = 3) => {
  if (!Number.isFinite(x)) return "—";
  const a = Math.abs(x);
  if (a !== 0 && (a < 1e-3 || a >= 1e4)) return x.toExponential(2);
  return x.toFixed(d);
};

// ---------------------------------------------------------------- 3次元ビュー

function makeViewer(el, { cam = [4.2, 3.4, 5.2], target = [0, 0.6, 0] } = {}) {
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setClearColor(0xf4f5f2);
  el.appendChild(renderer.domElement);
  // ホイールはページのスクロールに使い，拡大縮小はピンチ（Ctrl / ⌘ + ホイール）だけにする
  renderer.domElement.addEventListener(
    "wheel",
    (ev) => {
      if (!(ev.ctrlKey || ev.metaKey)) ev.stopImmediatePropagation();
    },
    { capture: true }
  );
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(40, 1, 0.01, 100);
  camera.position.set(...cam);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(...target);
  controls.enableDamping = true;
  scene.add(new THREE.AmbientLight(0xffffff, 1.1));
  const sun = new THREE.DirectionalLight(0xffffff, 1.6);
  sun.position.set(3, 6, 4);
  scene.add(sun);
  const fill = new THREE.DirectionalLight(0xffffff, 0.6);
  fill.position.set(-4, -2, -3);
  scene.add(fill);
  const group = new THREE.Group();
  scene.add(group);

  function resize() {
    const w = el.clientWidth, h = el.clientHeight;
    renderer.setSize(w, h, false);
    renderer.domElement.style.width = w + "px";
    renderer.domElement.style.height = h + "px";
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(el);
  resize();
  let visible = true;
  new IntersectionObserver(([e]) => (visible = e.isIntersecting)).observe(el);
  (function loop() {
    requestAnimationFrame(loop);
    if (!visible) return;
    controls.update();
    renderer.render(scene, camera);
  })();

  function clear() {
    for (const o of [...group.children]) {
      group.remove(o);
      o.geometry?.dispose();
      o.material?.dispose();
    }
  }
  return { scene, camera, renderer, group, clear, el };
}

// nx × ny の格子の曲面．pos(i, j) → [x, y, z] または null（描かない点），col(i, j) → [r, g, b]
function surface(nx, ny, pos, col, { wire = true } = {}) {
  const P = new Float32Array(nx * ny * 3);
  const C = new Float32Array(nx * ny * 3);
  const ok = new Uint8Array(nx * ny);
  for (let j = 0; j < ny; j++)
    for (let i = 0; i < nx; i++) {
      const k = j * nx + i;
      const p = pos(i, j);
      if (!p) continue;
      ok[k] = 1;
      P.set(p, 3 * k);
      C.set(col(i, j), 3 * k);
    }
  const idx = [];
  const lines = [];
  for (let j = 0; j < ny - 1; j++)
    for (let i = 0; i < nx - 1; i++) {
      const a = j * nx + i, b = a + 1, c = a + nx, d = c + 1;
      if (ok[a] && ok[b] && ok[c] && ok[d]) idx.push(a, c, b, b, c, d);
    }
  const step = Math.max(1, Math.round(Math.max(nx, ny) / 16));
  for (let j = 0; j < ny; j++)
    for (let i = 0; i < nx; i++) {
      const a = j * nx + i;
      if (!ok[a]) continue;
      if (j % step === 0 && i + 1 < nx && ok[a + 1]) lines.push(a, a + 1);
      if (i % step === 0 && j + 1 < ny && ok[a + nx]) lines.push(a, a + nx);
    }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(P, 3));
  g.setAttribute("color", new THREE.BufferAttribute(C, 3));
  g.setIndex(idx);
  g.computeVertexNormals();
  const mesh = new THREE.Mesh(
    g,
    new THREE.MeshLambertMaterial({ vertexColors: true, side: THREE.DoubleSide })
  );
  const out = [mesh];
  if (wire) {
    const lg = new THREE.BufferGeometry();
    lg.setAttribute("position", new THREE.BufferAttribute(P, 3));
    lg.setIndex(lines);
    out.push(
      new THREE.LineSegments(
        lg,
        new THREE.LineBasicMaterial({ color: 0x20262d, transparent: true, opacity: 0.18 })
      )
    );
  }
  return out;
}

function polyline(points, color, { dashed = false, width = 1 } = {}) {
  const g = new THREE.BufferGeometry().setFromPoints(points.map((p) => new THREE.Vector3(...p)));
  const m = dashed
    ? new THREE.LineDashedMaterial({ color, dashSize: 0.08, gapSize: 0.06, linewidth: width })
    : new THREE.LineBasicMaterial({ color, linewidth: width });
  const l = new THREE.Line(g, m);
  if (dashed) l.computeLineDistances();
  return l;
}

function axes(viewer, len = 2.4) {
  const a = new THREE.AxesHelper(len);
  a.material.transparent = true;
  a.material.opacity = 0.35;
  viewer.group.add(a);
}

function bindRange(id, onInput) {
  const el = document.getElementById(id);
  const out = el.parentElement.querySelector("output");
  const upd = () => {
    if (out) out.textContent = Number(el.value).toFixed(2);
    onInput();
  };
  el.addEventListener("input", upd);
  if (out) out.textContent = Number(el.value).toFixed(2);
  return () => Number(el.value);
}
function radio(name, onChange) {
  for (const el of document.querySelectorAll(`input[name="${name}"]`)) el.addEventListener("change", onChange);
  return () => document.querySelector(`input[name="${name}"]:checked`).value;
}

// ---------------------------------------------------------------- 1. Gaussian の W₂ 測地線

(function gaussianSection() {
  const viewer = makeViewer(document.getElementById("view-gauss"), { cam: [4.4, 3.6, 5.4], target: [0, 0.6, 0] });
  const nx = 161, nt = 41, X = 6;
  const draw = () => {
    const m0 = g.m0(), s0 = g.s0(), m1 = g.m1(), s1 = g.s1(), mode = g.mode();
    const pdf = (x, m, s) => Math.exp(-((x - m) ** 2) / (2 * s * s)) / Math.sqrt(2 * Math.PI * s * s);
    const p = (x, t) =>
      mode === "w2"
        ? pdf(x, (1 - t) * m0 + t * m1, (1 - t) * s0 + t * s1)
        : (1 - t) * pdf(x, m0, s0) + t * pdf(x, m1, s1);
    let pmax = 0;
    for (let j = 0; j < nt; j++)
      for (let i = 0; i < nx; i++) pmax = Math.max(pmax, p(-X + (2 * X * i) / (nx - 1), j / (nt - 1)));
    const hs = 2 / pmax;
    viewer.clear();
    axes(viewer, 0.01);
    const xs = (i) => -X + (2 * X * i) / (nx - 1);
    viewer.group.add(
      ...surface(
        nx,
        nt,
        (i, j) => [xs(i) / 2, p(xs(i), j / (nt - 1)) * hs, (j / (nt - 1)) * 4 - 2],
        (i, j) => lerpStops([hex(0x2c5aa0), hex(0x7c3d99), hex(0xb45309)], j / (nt - 1)),
        { wire: true }
      )
    );
    for (const t of [0, 0.5, 1]) {
      const pts = [];
      for (let i = 0; i < nx; i++) pts.push([xs(i) / 2, p(xs(i), t) * hs + 0.004, t * 4 - 2]);
      viewer.group.add(polyline(pts, 0x111111));
    }
    const w2 = Math.hypot(m0 - m1, s0 - s1);
    document.getElementById("g-value").innerHTML =
      mode === "w2"
        ? `W₂(μ₀, μ₁) = √((m₀−m₁)² + (σ₀−σ₁)²) = <b>${fmt(w2)}</b><br>各 t で μ<sub>t</sub> は Gaussian で，W₂(μ<sub>s</sub>, μ<sub>t</sub>) = |s − t|·${fmt(w2)}．黒線は t = 0, 1/2, 1．`
        : `混合 (1−t)μ₀ + tμ₁ は t = 1/2 で山が二つになり，Gaussian の族から外れる．W₂ の測地線ではない．黒線は t = 0, 1/2, 1．`;
  };
  const g = {
    m0: bindRange("g-m0", () => draw()),
    s0: bindRange("g-s0", () => draw()),
    m1: bindRange("g-m1", () => draw()),
    s1: bindRange("g-s1", () => draw()),
    mode: radio("g-mode", () => draw()),
  };
  draw();
})();

// ---------------------------------------------------------------- 2. 正・零・負の曲率の例

(function exampleSection() {
  const viewer = makeViewer(document.getElementById("view-example"), { cam: [4.6, 4.2, 5.0], target: [0, 0.7, 0] });
  const n = 81, R = 1.6;
  let state = {};
  const K = (z1, z2) => {
    const { eps, kappa } = state;
    return (eps * kappa * kappa) / (1 + kappa * kappa * (z1 * z1 + eps * eps * z2 * z2)) ** 2;
  };
  const sigma1 = (z1, z2) => state.c + (state.kappa / 2) * (z1 * z1 + state.eps * z2 * z2);
  const draw = () => {
    state = { eps: Number(e.eps()), kappa: e.kappa(), c: e.c() };
    const k2 = state.kappa ** 2;
    const zs = (i) => -R + (2 * R * i) / (n - 1);
    viewer.clear();
    axes(viewer);
    const [mesh, wire] = surface(
      n,
      n,
      (i, j) => {
        const s = sigma1(zs(i), zs(j));
        return s > 0.02 ? [zs(i), s - state.c, zs(j)] : null;
      },
      (i, j) => {
        const v = K(zs(i), zs(j)) / k2;
        return diverging(Math.sign(v) * Math.sqrt(Math.abs(v)));
      }
    );
    viewer.group.add(mesh, wire);
    viewer.surface = mesh;
    document.getElementById("e-cmin").textContent = fmt(-k2, 2);
    document.getElementById("e-cmax").textContent = fmt(k2, 2);
  };
  const e = {
    eps: radio("e-eps", () => draw()),
    kappa: bindRange("e-kappa", () => draw()),
    c: bindRange("e-c", () => draw()),
  };
  draw();

  const ray = new THREE.Raycaster();
  const mouse = new THREE.Vector2();
  const out = document.getElementById("e-value");
  viewer.renderer.domElement.addEventListener("pointermove", (ev) => {
    const r = viewer.renderer.domElement.getBoundingClientRect();
    mouse.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(mouse, viewer.camera);
    const hit = ray.intersectObject(viewer.surface)[0];
    if (!hit) return;
    const p = viewer.group.worldToLocal(hit.point.clone());
    const z1 = p.x, z2 = p.z;
    const k = K(z1, z2);
    out.innerHTML = `z = (${fmt(z1, 2)}, ${fmt(z2, 2)})<br>σ₁(z) = ${fmt(sigma1(z1, z2))}<br>𝒦(z) = <b>${fmt(k, 4)}</b>`;
  });
})();

// ---------------------------------------------------------------- 3. 学習した VAE

(async function vaeSection() {
  const view = document.getElementById("view-vae");
  view.insertAdjacentHTML("beforeend", '<div class="loading">データを読み込み中…</div>');
  let D;
  try {
    D = await (await fetch("data/vae.json")).json();
  } catch (err) {
    view.querySelector(".loading").textContent = "データを読み込めなかった．";
    return;
  }
  view.querySelector(".loading").remove();
  const img = (src) =>
    new Promise((res) => {
      const im = new Image();
      im.onload = () => res(im);
      im.src = src;
    });
  const [tilesMean, tilesStd, stripMean, stripStd] = await Promise.all(
    ["tiles-mean", "tiles-std", "geodesic-mean", "geodesic-std"].map((n) => img(`data/${n}.png`))
  );

  const g = D.grid, N = g * g;
  const logs = Float64Array.from(D.detG, (d) => 0.5 * Math.log10(Math.max(d, 1e-300)));
  const logsMean = Float64Array.from(D.detGmean, (d) => 0.5 * Math.log10(Math.max(d, 1e-300)));
  const quant = (arr, q) => {
    const s = Float64Array.from(arr).sort();
    return s[Math.min(s.length - 1, Math.floor(q * s.length))];
  };
  // 曲率は値の幅が大きいので対称な対数で色を付ける
  const symlog = (arr) => {
    const abs = arr.map(Math.abs);
    const k0 = Math.max(quant(abs, 0.5), 1e-12);
    const kc = Math.max(quant(abs, 0.98), k0 * 1.01);
    const L = Math.log1p(kc / k0);
    return { f: (k) => Math.sign(k) * Math.min(1, Math.log1p(Math.abs(k) / k0) / L), kc };
  };
  const scales = {
    K: symlog(D.K),
    Kmean: symlog(D.Kmean),
    detG: { lo: quant(logs, 0.01), hi: quant(logs, 0.99) },
  };
  const colorOf = (q, k) => {
    if (q === "detG") {
      const s = scales.detG;
      return sequential((logs[k] - s.lo) / (s.hi - s.lo));
    }
    return diverging(scales[q].f(D[q][k]));
  };

  // 座標の正規化
  const toUnit = (z) => [((z[0] - D.lo[0]) / D.span) * 4 - 2, ((z[1] - D.lo[1]) / D.span) * 4 - 2];
  const hlo = quant(logs, 0.01), hhi = quant(logs, 0.995);
  const height = (k) => (Math.min(Math.max(logs[k], hlo), hhi) - hlo) / (hhi - hlo) * 1.6;
  const heightAt = (z) => {
    const u = ((z[0] - D.lo[0]) / D.span) * (g - 1), v = ((z[1] - D.lo[1]) / D.span) * (g - 1);
    const i = Math.min(g - 2, Math.max(0, Math.floor(u))), j = Math.min(g - 2, Math.max(0, Math.floor(v)));
    const a = u - i, b = v - j;
    const h = (ii, jj) => height(jj * g + ii);
    return (1 - a) * (1 - b) * h(i, j) + a * (1 - b) * h(i + 1, j) + (1 - a) * b * h(i, j + 1) + a * b * h(i + 1, j + 1);
  };
  let pcaScale = 0;
  for (let k = 0; k < 3 * N; k++) pcaScale = Math.max(pcaScale, Math.abs(D.pca[k]));
  pcaScale = 2.2 / pcaScale;

  const viewer = makeViewer(view, { cam: [3.6, 4.2, 4.6], target: [0, 0.5, 0] });
  const pairSel = document.getElementById("v-pair");
  D.geodesics.forEach((geo, i) => pairSel.add(new Option(`${geo.from} → ${geo.to}`, i)));
  const shape = radio("v-shape", () => draw3d());
  const color = radio("v-color", () => {
    draw3d();
    drawLatent();
  });
  pairSel.addEventListener("change", () => {
    draw3d();
    drawLatent();
    drawStrips();
    drawLengths();
  });

  const reshape = (flat, n) => Array.from({ length: flat.length / n }, (_, i) => flat.slice(n * i, n * i + n));

  function draw3d() {
    const q = color(), sh = shape();
    viewer.clear();
    const pos =
      sh === "terrain"
        ? (i, j) => {
            const k = j * g + i;
            return [(i / (g - 1)) * 4 - 2, height(k), -((j / (g - 1)) * 4 - 2)];
          }
        : (i, j) => {
            const k = j * g + i;
            return [D.pca[3 * k] * pcaScale, D.pca[3 * k + 2] * pcaScale + 0.5, D.pca[3 * k + 1] * pcaScale];
          };
    viewer.group.add(...surface(g, g, pos, (i, j) => colorOf(q, j * g + i)));
    const geo = D.geodesics[pairSel.value];
    if (sh === "terrain") {
      const lift = (z) => {
        const u = toUnit(z);
        return [u[0], heightAt(z) + 0.03, -u[1]];
      };
      viewer.group.add(polyline(reshape(geo.path, 2).map(lift), 0x111111));
      viewer.group.add(polyline(reshape(geo.line, 2).map(lift), 0x111111, { dashed: true }));
    } else {
      const p3 = (v) => [v[0] * pcaScale, v[2] * pcaScale + 0.5, v[1] * pcaScale];
      viewer.group.add(polyline(reshape(geo.pathPca, 3).map(p3), 0x111111));
      viewer.group.add(polyline(reshape(geo.linePca, 3).map(p3), 0x111111, { dashed: true }));
    }
    // カラーバーと注記
    const bar = document.getElementById("v-colorbar");
    bar.classList.toggle("sequential", q === "detG");
    if (q === "detG") {
      document.getElementById("v-cmin").textContent = fmt(scales.detG.lo, 2);
      document.getElementById("v-cmid").textContent = "log₁₀ √det G";
      document.getElementById("v-cmax").textContent = fmt(scales.detG.hi, 2);
    } else {
      document.getElementById("v-cmin").textContent = fmt(-scales[q].kc);
      document.getElementById("v-cmid").textContent = "0（対称対数目盛）";
      document.getElementById("v-cmax").textContent = fmt(scales[q].kc);
    }
    const ex = D.pcaExplained.map((v) => (100 * v).toFixed(1) + "%").join("，");
    document.getElementById("v-note").innerHTML =
      sh === "terrain"
        ? "高さは面積の拡大率 √det G の対数．W₂ で測ると長い（decoder 分布が急に変わる）所が高い．実線が測地線，破線が潜在平面の直線．"
        : `像 F(𝒵) を主成分の上位3方向へ射影した（寄与率 ${ex}）．射影なので長さと曲がり方は正確には保たれない．`;
  }

  // --- 潜在平面 ---
  const cv = document.getElementById("latent");
  const ctx = cv.getContext("2d");
  const W = cv.width;
  const zToPx = (z) => [((z[0] - D.lo[0]) / D.span) * W, (1 - (z[1] - D.lo[1]) / D.span) * W];
  const pxToZ = (x, y) => [D.lo[0] + (x / W) * D.span, D.lo[1] + (1 - y / W) * D.span];
  const heat = document.createElement("canvas");
  heat.width = heat.height = g;
  const scatter = reshape(D.scatter, 2);

  function drawLatent(hover) {
    const q = color();
    const hctx = heat.getContext("2d");
    const im = hctx.createImageData(g, g);
    for (let j = 0; j < g; j++)
      for (let i = 0; i < g; i++) {
        const c = colorOf(q, j * g + i);
        const o = 4 * ((g - 1 - j) * g + i);
        im.data[o] = c[0] * 255;
        im.data[o + 1] = c[1] * 255;
        im.data[o + 2] = c[2] * 255;
        im.data[o + 3] = 255;
      }
    hctx.putImageData(im, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(heat, 0, 0, W, W);
    for (let k = 0; k < scatter.length; k++) {
      const [x, y] = zToPx(scatter[k]);
      ctx.fillStyle = DIGIT[D.labels[k]];
      ctx.globalAlpha = 0.55;
      ctx.fillRect(x - 1.5, y - 1.5, 3, 3);
    }
    ctx.globalAlpha = 1;
    D.geodesics.forEach((geo, gi) => {
      const sel = gi === Number(pairSel.value);
      const path = reshape(geo.path, 2).map(zToPx);
      ctx.strokeStyle = sel ? "#111" : "rgba(17,17,17,.25)";
      ctx.lineWidth = sel ? 2.5 : 1.2;
      ctx.setLineDash([]);
      ctx.beginPath();
      path.forEach(([x, y], k) => (k ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.stroke();
      if (sel) {
        const line = reshape(geo.line, 2).map(zToPx);
        ctx.setLineDash([6, 5]);
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.moveTo(...line[0]);
        ctx.lineTo(...line[line.length - 1]);
        ctx.stroke();
        ctx.setLineDash([]);
        for (const [pt, lab] of [[path[0], geo.from], [path[path.length - 1], geo.to]]) {
          ctx.fillStyle = "#fff";
          ctx.strokeStyle = "#111";
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.arc(pt[0], pt[1], 11, 0, 2 * Math.PI);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = "#111";
          ctx.font = "bold 13px system-ui";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(String(lab), pt[0], pt[1] + 0.5);
        }
      }
    });
    if (hover) {
      ctx.strokeStyle = "#111";
      ctx.lineWidth = 1;
      ctx.strokeRect(hover[0] - 6, hover[1] - 6, 12, 12);
    }
  }

  const hm = document.getElementById("hover-mean").getContext("2d");
  const hs = document.getElementById("hover-std").getContext("2d");
  hm.imageSmoothingEnabled = hs.imageSmoothingEnabled = false;
  function showTile(z) {
    const t = D.tiles;
    const i = Math.min(t - 1, Math.max(0, Math.floor(((z[0] - D.lo[0]) / D.span) * t)));
    const j = Math.min(t - 1, Math.max(0, Math.floor(((z[1] - D.lo[1]) / D.span) * t)));
    hm.drawImage(tilesMean, i * 28, j * 28, 28, 28, 0, 0, 112, 112);
    hs.drawImage(tilesStd, i * 28, j * 28, 28, 28, 0, 0, 112, 112);
    const gi = Math.min(g - 1, Math.max(0, Math.round(((z[0] - D.lo[0]) / D.span) * (g - 1))));
    const gj = Math.min(g - 1, Math.max(0, Math.round(((z[1] - D.lo[1]) / D.span) * (g - 1))));
    const k = gj * g + gi;
    document.getElementById("v-hover").innerHTML =
      `z = (${fmt(z[0], 2)}, ${fmt(z[1], 2)})<br>` +
      `√det G = ${fmt(Math.sqrt(D.detG[k]))}（平均だけ：${fmt(Math.sqrt(D.detGmean[k]))}）<br>` +
      `𝒦 = <b>${fmt(D.K[k])}</b>（平均だけ：${fmt(D.Kmean[k])}）`;
  }
  cv.addEventListener("pointermove", (ev) => {
    const r = cv.getBoundingClientRect();
    const x = ((ev.clientX - r.left) / r.width) * W, y = ((ev.clientY - r.top) / r.height) * W;
    drawLatent([x, y]);
    showTile(pxToZ(x, y));
  });
  cv.addEventListener("pointerleave", () => drawLatent());

  function drawStrips() {
    const p = Number(pairSel.value), f = D.frames;
    for (const [id, src] of [["strip-mean", stripMean], ["strip-std", stripStd]]) {
      const c = document.getElementById(id);
      c.width = f * 28;
      c.height = 2 * 28;
      const x = c.getContext("2d");
      x.imageSmoothingEnabled = false;
      x.drawImage(src, 0, 2 * p * 28, f * 28, 56, 0, 0, f * 28, 56);
    }
  }
  function drawLengths() {
    const geo = D.geodesics[pairSel.value];
    document.getElementById("v-lengths").innerHTML =
      `<tr><td>測地線の長さ L<sub>G</sub></td><td><b>${fmt(geo.lenGeodesic)}</b></td></tr>` +
      `<tr><td>直線の長さ L<sub>G</sub></td><td>${fmt(geo.lenLine)}</td></tr>` +
      `<tr><td>弦 W₂(μ<sub>z₀</sub>, μ<sub>z₁</sub>)</td><td>${fmt(geo.chord)}</td></tr>` +
      `<tr><td colspan="2" class="lab-note">弦 ≤ 測地線 ≤ 直線（命題「弦長は内在距離以下」）．長さは分割和 Σ W₂ で計算．</td></tr>`;
  }

  draw3d();
  drawLatent();
  showTile(reshape(D.geodesics[0].path, 2)[0]);
  drawStrips();
  drawLengths();
})();
