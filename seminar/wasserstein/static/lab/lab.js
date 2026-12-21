// 学習した VAE の潜在空間の可視化．3次元の描画は three.js（CDN）を使う．
// 描くのは analyze.py が学習データのあるセルの中心で計算した値だけで，補間はしない．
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
const DIV = [0x2c5aa0, 0x8fb0d8, 0xebebe6, 0xe39a8f, 0xb2302e].map(hex);
const SEQ = [0xf7f4e8, 0xe9b44c, 0xb2302e, 0x4a1338].map(hex);
const diverging = (v) => lerpStops(DIV, (v + 1) / 2); // v ∈ [-1, 1]
const sequential = (v) => lerpStops(SEQ, v); // v ∈ [0, 1]
const DIGIT = [
  0x1f77b4, 0xff7f0e, 0x2ca02c, 0xd62728, 0x9467bd,
  0x8c564b, 0xe377c2, 0x7f7f7f, 0xbcbd22, 0x17becf,
];
const fmt = (x, d = 3) => {
  if (!Number.isFinite(x)) return "—";
  const a = Math.abs(x);
  if (a !== 0 && (a < 1e-3 || a >= 1e4)) return x.toExponential(2);
  return x.toFixed(d);
};
const rgbCss = (c) => `rgb(${(c[0] * 255) | 0},${(c[1] * 255) | 0},${(c[2] * 255) | 0})`;

function radio(name, onChange) {
  for (const el of document.querySelectorAll(`input[name="${name}"]`)) el.addEventListener("change", onChange);
  return () => document.querySelector(`input[name="${name}"]:checked`).value;
}
const reshape = (flat, n) => Array.from({ length: flat.length / n }, (_, i) => flat.slice(n * i, n * i + n));
const quant = (arr, q) => {
  const s = Float64Array.from(arr).sort();
  return s[Math.min(s.length - 1, Math.floor(q * s.length))];
};

// ---------------------------------------------------------------- 3次元ビュー

function makeViewer(el) {
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setClearColor(0x22272e);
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
  camera.position.set(2.4, 2.9, 3.3);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, 0.4, 0);
  controls.enableDamping = true;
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
  return { group, clear };
}

function points(pos, col, size) {
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(pos), 3));
  g.setAttribute("color", new THREE.BufferAttribute(new Float32Array(col), 3));
  return new THREE.Points(g, new THREE.PointsMaterial({ size, vertexColors: true, sizeAttenuation: false }));
}
function polyline(pts, color, dashed = false) {
  const g = new THREE.BufferGeometry().setFromPoints(pts.map((p) => new THREE.Vector3(...p)));
  const m = dashed
    ? new THREE.LineDashedMaterial({ color, dashSize: 0.08, gapSize: 0.06 })
    : new THREE.LineBasicMaterial({ color });
  const l = new THREE.Line(g, m);
  if (dashed) l.computeLineDistances();
  return l;
}
function markers(pts, color) {
  const g = new THREE.BufferGeometry().setFromPoints(pts.map((p) => new THREE.Vector3(...p)));
  return new THREE.Points(g, new THREE.PointsMaterial({ color, size: 3, sizeAttenuation: false }));
}

// ---------------------------------------------------------------- 本体

(async function main() {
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

  const g = D.grid, M = D.cells.length, cellSize = D.span / g;
  document.getElementById("grid-desc").textContent = `${g} × ${g}`;
  document.getElementById("min-count").textContent = D.minCount;
  // セル番号 → データ配列の添字（データのないセルは -1）
  const where = new Int32Array(g * g).fill(-1);
  D.cells.forEach((c, k) => (where[c] = k));
  const cellCenter = (c) => [D.lo[0] + ((c % g) + 0.5) * cellSize, D.lo[1] + (Math.floor(c / g) + 0.5) * cellSize];
  const L = Float64Array.from(D.detG, (d) => 0.5 * Math.log10(d));
  // 表示範囲：データのあるセルを囲む正方形（2セル分の余白）
  const VB = (() => {
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const c of D.cells) {
      const [x, y] = cellCenter(c);
      x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
    }
    const s = Math.max(x1 - x0, y1 - y0) + 5 * cellSize;
    return { x0: (x0 + x1) / 2 - s / 2, y0: (y0 + y1) / 2 - s / 2, s };
  })();

  // 色の目盛（データのあるセルの値だけから決める．線形で，98% 点を端とし，それを超える値は端の色）
  const kScale = (arr) => quant(arr.map(Math.abs), 0.98);
  D.Kdiff = D.K.map((v, k) => v - D.Kmean[k]);
  const scales = {
    K: kScale(D.K),
    Kmean: kScale(D.Kmean),
    Kdiff: kScale(D.Kdiff),
    stdShare: quant(D.stdShare, 0.98),
    detG: { lo: Math.min(...L), hi: Math.max(...L) },
  };
  const colorOf = (q, k) => {
    if (q === "label") return hex(DIGIT[D.cellLabel[k]]);
    if (q === "stdShare") return sequential(D.stdShare[k] / scales.stdShare);
    if (q === "detG") return sequential((L[k] - scales.detG.lo) / (scales.detG.hi - scales.detG.lo));
    return diverging(Math.max(-1, Math.min(1, D[q][k] / scales[q])));
  };

  // 3次元の座標
  const toUnit = (z) => [((z[0] - VB.x0) / VB.s) * 4 - 2, ((z[1] - VB.y0) / VB.s) * 4 - 2];
  const hOf = (l) => ((l - scales.detG.lo) / (scales.detG.hi - scales.detG.lo)) * 1.4;
  let pcaScale = 0;
  for (const v of D.pca) pcaScale = Math.max(pcaScale, Math.abs(v));
  pcaScale = 2.0 / pcaScale;
  const p3 = (v) => [v[0] * pcaScale, v[2] * pcaScale + 0.4, v[1] * pcaScale];

  const viewer = makeViewer(view);
  const pairSel = document.getElementById("v-pair");
  D.geodesics.forEach((geo, i) => pairSel.add(new Option(`${geo.from} → ${geo.to}`, i)));
  const shape = radio("v-shape", () => draw3d());
  const color = radio("v-color", () => {
    draw3d();
    drawLatent();
  });
  const sizeEl = document.getElementById("v-size");
  sizeEl.addEventListener("input", () => draw3d());
  pairSel.addEventListener("change", () => {
    draw3d();
    drawLatent();
    drawStrips();
    drawLengths();
  });

  function draw3d() {
    const q = color(), sh = shape();
    viewer.clear();
    const pos = [], col = [];
    for (let k = 0; k < M; k++) {
      let p;
      if (sh === "terrain") {
        const u = toUnit(cellCenter(D.cells[k]));
        p = [u[0], hOf(L[k]), -u[1]];
      } else p = p3(D.pca.slice(3 * k, 3 * k + 3));
      pos.push(...p);
      col.push(...colorOf(q, k));
    }
    viewer.group.add(points(pos, col, Number(sizeEl.value)));
    // 測地線と直線：経路上の各点で直接計算した値で描く
    const geo = D.geodesics[pairSel.value];
    if (sh === "terrain") {
      const lift = (zs, dets) =>
        reshape(zs, 2).map((z, m) => {
          const u = toUnit(z);
          return [u[0], hOf(0.5 * Math.log10(dets[m])) + 0.02, -u[1]];
        });
      const gp = lift(geo.path, geo.detGpath), lp = lift(geo.line, geo.detGline);
      const mp = lift(geo.pathMean, geo.detGpathMean);
      viewer.group.add(polyline(gp, 0xffffff), markers(gp, 0xffffff));
      viewer.group.add(polyline(mp, 0x4cc9f0), markers(mp, 0x4cc9f0));
      viewer.group.add(polyline(lp, 0xffd166, true));
    } else {
      const gp = reshape(geo.pathPca, 3).map(p3), lp = reshape(geo.linePca, 3).map(p3);
      const mp = reshape(geo.pathMeanPca, 3).map(p3);
      viewer.group.add(polyline(gp, 0xffffff), markers(gp, 0xffffff));
      viewer.group.add(polyline(mp, 0x4cc9f0), markers(mp, 0x4cc9f0));
      viewer.group.add(polyline(lp, 0xffd166, true));
    }
    // カラーバーと注記
    const bar = document.getElementById("v-colorbar");
    bar.style.display = q === "label" ? "none" : "";
    bar.classList.toggle("sequential", q === "detG" || q === "stdShare");
    if (q === "stdShare") {
      document.getElementById("v-cmin").textContent = "0%";
      document.getElementById("v-cmid").textContent = "tr(J_σᵀJ_σ) / tr G";
      document.getElementById("v-cmax").textContent = `≥ ${(100 * scales.stdShare).toFixed(0)}%`;
    } else if (q === "detG") {
      document.getElementById("v-cmin").textContent = fmt(scales.detG.lo, 2);
      document.getElementById("v-cmid").textContent = "log₁₀ √det G";
      document.getElementById("v-cmax").textContent = fmt(scales.detG.hi, 2);
    } else if (q !== "label") {
      document.getElementById("v-cmin").textContent = "≤ " + fmt(-scales[q]);
      document.getElementById("v-cmid").textContent = "0（線形）";
      document.getElementById("v-cmax").textContent = "≥ " + fmt(scales[q]);
    }
    const ex = D.pcaExplained.map((v) => (100 * v).toFixed(1) + "%").join("，");
    document.getElementById("v-note").innerHTML =
      (sh === "terrain"
        ? "横の2方向が潜在平面の座標 z，高さが面積の拡大率 √det G の対数．"
        : `像 F(z) を主成分の上位3方向へ射影した（寄与率 ${ex}）．射影なので長さと曲がり方は正確には保たれない．`) +
      `点は ${M} 個（データのあるセル）．`;
  }

  // ---------------------------------------------------------------- 潜在平面
  const cv = document.getElementById("latent");
  const ctx = cv.getContext("2d");
  const W = cv.width, px = (cellSize / VB.s) * W;
  const zToPx = (z) => [((z[0] - VB.x0) / VB.s) * W, (1 - (z[1] - VB.y0) / VB.s) * W];
  const pxToZ = (x, y) => [VB.x0 + (x / W) * VB.s, VB.y0 + (1 - y / W) * VB.s];
  // セルの左上の画素位置
  const cellPx = (c) => {
    const [x, y] = cellCenter(c);
    const [X, Y] = zToPx([x - cellSize / 2, y + cellSize / 2]);
    return [X, Y];
  };

  function drawLatent(hoverCell) {
    const q = color();
    ctx.fillStyle = "#d9dbd6";
    ctx.fillRect(0, 0, W, W);
    for (let k = 0; k < M; k++) {
      const c = D.cells[k];
      const [X, Y] = cellPx(c);
      ctx.fillStyle = rgbCss(colorOf(q, k));
      ctx.fillRect(Math.floor(X), Math.floor(Y), Math.ceil(px) + 1, Math.ceil(px) + 1);
    }
    D.geodesics.forEach((geo, gi) => {
      const sel = gi === Number(pairSel.value);
      const path = reshape(geo.path, 2).map(zToPx);
      ctx.strokeStyle = sel ? "#111" : "rgba(17,17,17,.3)";
      ctx.lineWidth = sel ? 5 : 1.2;
      ctx.setLineDash([]);
      ctx.beginPath();
      path.forEach(([x, y], k) => (k ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.stroke();
      if (!sel) return;
      const mpath = reshape(geo.pathMean, 2).map(zToPx);
      ctx.strokeStyle = "#22d3ee";
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      mpath.forEach(([x, y], k) => (k ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.stroke();
      ctx.strokeStyle = "#111";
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
    });
    if (hoverCell !== undefined) {
      const [X, Y] = cellPx(hoverCell);
      ctx.strokeStyle = "#111";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(X - 1, Y - 1, px + 2, px + 2);
    }
  }

  const hm = document.getElementById("hover-mean").getContext("2d");
  const hs = document.getElementById("hover-std").getContext("2d");
  hm.imageSmoothingEnabled = hs.imageSmoothingEnabled = false;
  function showCell(z) {
    const i = Math.floor(((z[0] - D.lo[0]) / D.span) * g), j = Math.floor(((z[1] - D.lo[1]) / D.span) * g);
    if (i < 0 || j < 0 || i >= g || j >= g) return undefined;
    const c = j * g + i, k = where[c];
    const out = document.getElementById("v-hover");
    if (k < 0) {
      hm.clearRect(0, 0, 112, 112);
      hs.clearRect(0, 0, 112, 112);
      out.innerHTML = "学習データのないセル．decoder の外挿になるので値を示さない．";
      return c;
    }
    // 画像は粗い格子（tiles × tiles）の点で計算してあるので，最も近い格子点のものを示す
    const t = D.tiles, cz = cellCenter(c);
    const ti = Math.min(t - 1, Math.floor(((cz[0] - D.lo[0]) / D.span) * t));
    const tj = Math.min(t - 1, Math.floor(((cz[1] - D.lo[1]) / D.span) * t));
    hm.drawImage(tilesMean, ti * 28, tj * 28, 28, 28, 0, 0, 112, 112);
    hs.drawImage(tilesStd, ti * 28, tj * 28, 28, 28, 0, 0, 112, 112);
    const tz = [D.lo[0] + ((ti + 0.5) / t) * D.span, D.lo[1] + ((tj + 0.5) / t) * D.span];
    out.innerHTML =
      `セルの中心 z = (${fmt(cz[0], 2)}, ${fmt(cz[1], 2)})，データ ${D.counts[k]} 点（最多は ${D.cellLabel[k]}）<br>` +
      `√det G = ${fmt(Math.sqrt(D.detG[k]))}（平均だけ：${fmt(Math.sqrt(D.detGmean[k]))}）<br>` +
      `𝒦 = <b>${fmt(D.K[k], 4)}</b>（平均だけ：${fmt(D.Kmean[k], 4)}）<br>` +
      `標準偏差の寄与 tr(J<sub>σ</sub><sup>𝖳</sup>J<sub>σ</sub>) / tr G = <b>${(100 * D.stdShare[k]).toFixed(1)}%</b><br>` +
      `<span class="lab-note">画像は z = (${fmt(tz[0], 2)}, ${fmt(tz[1], 2)}) で計算したもの</span>`;
    return c;
  }
  cv.addEventListener("pointermove", (ev) => {
    const r = cv.getBoundingClientRect();
    const x = ((ev.clientX - r.left) / r.width) * W, y = ((ev.clientY - r.top) / r.height) * W;
    drawLatent(showCell(pxToZ(x, y)));
  });
  cv.addEventListener("pointerleave", () => drawLatent());

  function drawStrips() {
    const p = Number(pairSel.value), f = D.frames;
    for (const [id, src] of [["strip-mean", stripMean], ["strip-std", stripStd]]) {
      const c = document.getElementById(id);
      c.width = f * 28;
      c.height = 3 * 28;
      const x = c.getContext("2d");
      x.imageSmoothingEnabled = false;
      x.drawImage(src, 0, 3 * p * 28, f * 28, 84, 0, 0, f * 28, 84);
    }
  }
  function drawLengths() {
    const geo = D.geodesics[pairSel.value];
    const out = (a) => `${a.filter((b) => !b).length} / ${a.length}`;
    document.getElementById("v-lengths").innerHTML =
      `<tr><th></th><th>W₂ で測る</th><th>平均だけで測る</th></tr>` +
      `<tr><td><span class="sw sw-w2"></span>W₂ の測地線</td><td><b>${fmt(geo.lenGeodesic)}</b></td><td>${fmt(geo.lenGeodesicMeanOnly)}</td></tr>` +
      `<tr><td><span class="sw sw-mean"></span>平均だけの測地線</td><td>${fmt(geo.lenMeanPath)}</td><td><b>${fmt(geo.lenMeanPathMeanOnly)}</b></td></tr>` +
      `<tr><td><span class="sw sw-line"></span>直線</td><td>${fmt(geo.lenLine)}</td><td></td></tr>` +
      `<tr><td>弦 W₂(μ<sub>z₀</sub>, μ<sub>z₁</sub>)</td><td>${fmt(geo.chord)}</td><td></td></tr>` +
      `<tr><td>データのないセルを通る点</td><td colspan="2">W₂：${out(geo.pathInData)}，平均だけ：${out(geo.pathMeanInData)}</td></tr>` +
      `<tr><td colspan="3" class="lab-note">長さは分割和（W₂ なら Σ W₂，平均だけなら Σ ‖Δm‖）．それぞれの計量では自分の測地線がいちばん短い．W₂ で測った二つの測地線の差が，標準偏差の効きである．</td></tr>`;
  }

  // 標準偏差の効きの要約
  {
    const med = (a) => quant(a, 0.5);
    const absK = D.K.map(Math.abs), absKd = D.Kdiff.map(Math.abs);
    const sign = D.K.filter((v, k) => Math.sign(v) !== Math.sign(D.Kmean[k])).length;
    const gaps = D.geodesics.map((g) => 100 * (g.lenMeanPath / g.lenGeodesic - 1));
    const card = (v, l) => `<div class="stat"><b>${v}</b><span>${l}</span></div>`;
    document.getElementById("v-stats").innerHTML =
      card(`${(100 * med(D.stdShare)).toFixed(0)}%`, "計量のトレースのうち標準偏差の項の割合（中央値）") +
      card(`${(100 * quant(D.stdShare, 0.05)).toFixed(0)}–${(100 * quant(D.stdShare, 0.95)).toFixed(0)}%`, "同じ割合の 5〜95% 点（セルによる差）") +
      card(`${fmt(med(absKd), 4)}`, `曲率の差 |𝒦 − 𝒦<sub>平均だけ</sub>| の中央値（|𝒦| の中央値は ${fmt(med(absK), 4)}）`) +
      card(`${((100 * sign) / M).toFixed(0)}%`, "曲率の符号が平均だけの場合と逆になるセルの割合") +
      card(`${Math.min(...gaps).toFixed(2)}–${Math.max(...gaps).toFixed(2)}%`, "平均だけの測地線が W₂ で測って W₂ の測地線より長い割合（6組）");
  }

  draw3d();
  drawLatent();
  showCell(reshape(D.geodesics[0].path, 2)[0]);
  drawStrips();
  drawLengths();
})();
