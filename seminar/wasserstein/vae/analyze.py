"""学習済み VAE の引き戻し計量 G・Gauss 曲率・測地線を計算し，サイト用のデータを書き出す.

    python3 seminar/wasserstein/vae/analyze.py --ckpt <train.py の出力> --out seminar/wasserstein/static/lab/data

第5章の公式をそのまま使う：
    G = J_F^T J_F,  P = J_F G^{-1} J_F^T,  B_ij = (I - P) ∂_i∂_j F,
    K = ((B_11, B_22) - |B_12|^2) / det G   （Gauss 方程式，d = 2）．
測地線は，分割した曲線の W_2 の和（命題「曲線の長さは W_2 の分割和の上限」）に対応する離散エネルギー
    E(c) = N Σ_k |F(c_{k+1}) - F(c_k)|^2 = N Σ_k W_2(mu_{c_k}, mu_{c_{k+1}})^2
を端点を固定して最小化して求める．
"""

import argparse
import json
import os

import numpy as np
import torch
from PIL import Image
from torch.func import jacfwd, vmap

from model import GaussianVAE, RBFStd

torch.set_default_dtype(torch.float64)

PAIRS = [(0, 6), (1, 7), (3, 8), (4, 9), (2, 5), (0, 1)]


def load(ckpt):
    ck = torch.load(ckpt, weights_only=False)
    model = GaussianVAE(n=ck["n"], d=2)
    model.std = RBFStd(ck["centers"], ck["lambdas"], ck["n"], ck["zeta"])
    model.load_state_dict(ck["state"])
    model = model.double().eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    return model, ck


def curvature(f, zs, batch=256):
    """各点の det G と Gauss 曲率 K（Gauss 方程式による）．f: R^2 -> R^N."""
    jac = vmap(jacfwd(f))
    hess = vmap(jacfwd(jacfwd(f)))
    dets, ks = [], []
    for i in range(0, len(zs), batch):
        z = zs[i : i + batch]
        J = jac(z)  # (b, N, 2)
        H = hess(z)  # (b, N, 2, 2)
        G = J.transpose(1, 2) @ J
        Ginv = torch.linalg.inv(G)
        # 接方向の成分 P H_ij = J G^{-1} J^T H_ij
        JtH = torch.einsum("bna,bnij->baij", J, H)
        tang = torch.einsum("bna,bac,bcij->bnij", J, Ginv, JtH)
        B = H - tang
        num = (B[:, :, 0, 0] * B[:, :, 1, 1]).sum(1) - (B[:, :, 0, 1] ** 2).sum(1)
        det = torch.linalg.det(G)
        dets.append(det)
        ks.append(num / det)
    return torch.cat(dets), torch.cat(ks)


def geodesic(f, z0, z1, n_seg=40, steps=2500):
    t = torch.linspace(0, 1, n_seg + 1)[:, None]
    line = (1 - t) * z0 + t * z1
    inner = line[1:-1].clone().requires_grad_(True)
    opt = torch.optim.Adam([inner], lr=5e-3)
    for _ in range(steps):
        c = torch.cat([z0[None], inner, z1[None]])
        e = n_seg * ((f(c[1:]) - f(c[:-1])) ** 2).sum()
        opt.zero_grad()
        e.backward()
        opt.step()
    return torch.cat([z0[None], inner.detach(), z1[None]]), line


def length(f, c):
    """分割和 Σ W_2(mu_{c_k}, mu_{c_{k+1}})（式 (1) より Σ |F(c_{k+1}) - F(c_k)|）．"""
    return (f(c[1:]) - f(c[:-1])).norm(dim=1).sum().item()


def to_png(tiles, rows, cols, path, vmax=1.0):
    """tiles: (rows*cols, 784) を 28x28 のタイルに並べた PNG を書く．"""
    a = np.clip(np.asarray(tiles) / vmax, 0, 1).reshape(rows, cols, 28, 28)
    img = (a.transpose(0, 2, 1, 3).reshape(rows * 28, cols * 28) * 255).astype(np.uint8)
    Image.fromarray(img).save(path, optimize=True)


def r(x, nd=5):
    return [float(f"{v:.{nd}g}") for v in np.asarray(x).ravel()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--grid", type=int, default=120)
    p.add_argument("--min-count", type=int, default=3)
    p.add_argument("--tiles", type=int, default=20)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    model, ck = load(a.ckpt)
    n = ck["n"]
    F = model.param_map
    Fm = model.mean
    z_train, y_train = ck["z_train"].double(), ck["y_train"]

    lo = torch.quantile(z_train, 0.005, dim=0)
    hi = torch.quantile(z_train, 0.995, dim=0)
    pad = 0.15 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    # 縦横を同じ縮尺にする
    span = (hi - lo).max()
    mid = (hi + lo) / 2
    lo, hi = mid - span / 2, mid + span / 2

    # 格子はセルの中心で計算する．学習データの符号化が min_count 点以上入るセルだけを残し，
    # データのない領域（decoder の外挿）は計算も表示もしない．
    g = a.grid
    u = (torch.arange(g) + 0.5) / g
    zz = torch.stack(torch.meshgrid(lo[0] + u * span, lo[1] + u * span, indexing="xy"), -1).reshape(-1, 2)
    ij = ((z_train - lo) / span * g).floor().long()
    inside = ((ij >= 0) & (ij < g)).all(1)
    counts = torch.bincount(ij[inside, 1] * g + ij[inside, 0], minlength=g * g)
    cells = torch.nonzero(counts >= a.min_count).squeeze(1)
    lab_counts = torch.bincount(
        (ij[inside, 1] * g + ij[inside, 0]) * 10 + y_train[inside], minlength=g * g * 10
    ).reshape(g * g, 10)
    cell_label = lab_counts[cells].argmax(1)
    zs = zz[cells]
    print(f"cells with data: {len(cells)} / {g * g}", flush=True)

    print("curvature (W2: mean + std) ...", flush=True)
    det, K = curvature(F, zs)
    print("curvature (mean only) ...", flush=True)
    det_m, K_m = curvature(Fm, zs)

    with torch.no_grad():
        Fz = F(zs)
    Fmean = Fz.mean(0)
    Fc = Fz - Fmean
    _, S, V = torch.linalg.svd(Fc, full_matrices=False)
    pca = Fc @ V[:3].T
    explained = (S[:3] ** 2 / (S**2).sum()).tolist()
    support = set(cells.tolist())

    def in_support(c):
        k = ((c - lo) / span * g).floor().long()
        return [bool((0 <= k[m]).all() and (k[m] < g).all() and int(k[m, 1] * g + k[m, 0]) in support) for m in range(len(c))]

    print("geodesics ...", flush=True)
    med = {}
    for k in range(10):
        zk = z_train[y_train == k]
        m = zk.median(0).values
        med[k] = zk[(zk - m).norm(dim=1).argmin()]
    geos = []
    frames = 9
    strip_tiles, strip_std = [], []
    for ia, ib in PAIRS:
        z0, z1 = med[ia], med[ib]
        path, line = geodesic(F, z0, z1)
        with torch.no_grad():
            Lg, Ll = length(F, path), length(F, line)
            chord = (F(z1[None]) - F(z0[None])).norm().item()
            idx = torch.linspace(0, len(path) - 1, frames).round().long()
            for c in (path, line):
                strip_tiles.append(model.mean(c[idx]).numpy())
                strip_std.append(model.std(c[idx]).numpy())
            det_path, Kpath = curvature(F, path)
            det_line = curvature(F, line)[0]
            pca_path = (F(path) - Fmean) @ V[:3].T
            pca_line = (F(line) - Fmean) @ V[:3].T
        geos.append(
            {
                "from": ia,
                "to": ib,
                "path": r(path, 5),
                "line": r(line, 5),
                "lenGeodesic": Lg,
                "lenLine": Ll,
                "chord": chord,
                "Kpath": r(Kpath, 4),
                "detGpath": r(det_path, 4),
                "detGline": r(det_line, 4),
                "pathInData": in_support(path),
                "lineInData": in_support(line),
                "pathPca": r(pca_path, 4),
                "linePca": r(pca_line, 4),
            }
        )
        print(f"  {ia}->{ib}: L_geo={Lg:.3f} L_line={Ll:.3f} chord={chord:.3f}", flush=True)
    to_png(np.concatenate(strip_tiles), 2 * len(PAIRS), frames, os.path.join(a.out, "geodesic-mean.png"))
    smax = float(ck["zeta"] ** -0.5)
    to_png(np.concatenate(strip_std), 2 * len(PAIRS), frames, os.path.join(a.out, "geodesic-std.png"), vmax=smax)

    # ホバー用：格子点での平均と標準偏差の画像
    t = a.tiles
    ut = (torch.arange(t) + 0.5) / t
    zt = torch.stack(torch.meshgrid(lo[0] + ut * span, lo[1] + ut * span, indexing="xy"), -1).reshape(-1, 2)
    with torch.no_grad():
        to_png(model.mean(zt).numpy(), t, t, os.path.join(a.out, "tiles-mean.png"))
        to_png(model.std(zt).numpy(), t, t, os.path.join(a.out, "tiles-std.png"), vmax=smax)

    gsel = torch.Generator().manual_seed(1)
    sel = torch.randperm(len(z_train), generator=gsel)[:3000]
    out = {
        "n": n,
        "grid": g,
        "minCount": a.min_count,
        "cells": cells.tolist(),
        "counts": counts[cells].tolist(),
        "cellLabel": cell_label.tolist(),
        "lo": lo.tolist(),
        "span": span.item(),
        "sigmaMax": smax,
        "detG": r(det, 4),
        "K": r(K, 4),
        "detGmean": r(det_m, 4),
        "Kmean": r(K_m, 4),
        "pca": r(pca, 4),
        "pcaExplained": explained,
        "scatter": r(z_train[sel], 4),
        "labels": y_train[sel].tolist(),
        "centers": r(ck["centers"], 4),
        "tiles": t,
        "geodesics": geos,
        "frames": frames,
    }
    with open(os.path.join(a.out, "vae.json"), "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print("K range", K.min().item(), K.max().item(), "median |K|", K.abs().median().item())
    print("wrote", a.out)


if __name__ == "__main__":
    main()
