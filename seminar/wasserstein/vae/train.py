"""MNIST で対角 Gaussian decoder の VAE を学習する.

    python3 seminar/wasserstein/vae/train.py --mnist <MNIST の gz があるディレクトリ> --out <出力 .pt>

第1段階：標準偏差を定数 SIGMA0 に固定して，平均 m(z) と encoder を ELBO で学習する．
第2段階：平均を固定し，RBF の標準偏差 sigma(z) を Gaussian の対数尤度で学習する
（Arvanitidis--Hansen--Hauberg, ICLR 2018 の2段階学習）．
"""

import argparse
import math
import os

import torch

from model import GaussianVAE, NetStd, RBFStd, load_idx_images, load_idx_labels

SIGMA0 = 0.1


def kmeans(z, k, iters=50, seed=0):
    g = torch.Generator().manual_seed(seed)
    c = z[torch.randperm(len(z), generator=g)[:k]].clone()
    for _ in range(iters):
        a = torch.cdist(z, c).argmin(1)
        for j in range(k):
            if (a == j).any():
                c[j] = z[a == j].mean(0)
    return c, torch.cdist(z, c).argmin(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mnist", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--std-epochs", type=int, default=15)
    p.add_argument("--centers", type=int, default=64)
    p.add_argument("--sigma-max", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--std", choices=["net", "rbf"], default="net")
    p.add_argument("--s-min", type=float, default=0.03)
    p.add_argument("--init", help="第1段階を学習済みの checkpoint から読み込む（潜在空間を揃えて比較するため）")
    a = p.parse_args()
    torch.manual_seed(a.seed)

    x = torch.from_numpy(load_idx_images(os.path.join(a.mnist, "train-images-idx3-ubyte.gz")))
    y = torch.from_numpy(load_idx_labels(os.path.join(a.mnist, "train-labels-idx1-ubyte.gz")))
    model = GaussianVAE(n=x.shape[1], d=2)

    # --- 第1段階：平均と encoder ---
    if a.init:
        st = torch.load(a.init, weights_only=False)["state"]
        model.load_state_dict({k: v for k, v in st.items() if k.startswith(("encoder.", "mean."))}, strict=False)
    opt = torch.optim.Adam(list(model.encoder.parameters()) + list(model.mean.parameters()), lr=1e-3)
    for ep in range(0 if a.init else a.epochs):
        perm = torch.randperm(len(x))
        tot = 0.0
        for i in range(0, len(x), 256):
            xb = x[perm[i : i + 256]]
            mu, logvar = model.encoder(xb)
            z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
            rec = ((model.mean(z) - xb) ** 2).sum(1) / (2 * SIGMA0**2)
            kl = 0.5 * (mu**2 + logvar.exp() - 1 - logvar).sum(1)
            loss = (rec + kl).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(xb)
        print(f"stage1 epoch {ep + 1}: loss {tot / len(x):.2f}", flush=True)

    # --- 第2段階：標準偏差（平均は固定） ---
    with torch.no_grad():
        zmu = model.encoder(x)[0]
    c = lam = None
    if a.std == "rbf":
        c, assign = kmeans(zmu, a.centers, seed=a.seed)
        lam = torch.empty(a.centers)
        for j in range(a.centers):
            r = (zmu[assign == j] - c[j]).norm(dim=1).mean() if (assign == j).any() else torch.tensor(1.0)
            lam[j] = 0.5 / (1.25 * r.clamp_min(1e-2)) ** 2
        model.std = RBFStd(c, lam, x.shape[1], zeta=1.0 / a.sigma_max**2)
        opt = torch.optim.Adam(model.std.parameters(), lr=1e-2)
    else:
        model.std = NetStd(x.shape[1], 2, a.s_min)
        opt = torch.optim.Adam(model.std.parameters(), lr=1e-3)
    for ep in range(a.std_epochs):
        perm = torch.randperm(len(x))
        tot = 0.0
        for i in range(0, len(x), 256):
            idx = perm[i : i + 256]
            xb, zb = x[idx], zmu[idx]
            with torch.no_grad():
                m = model.mean(zb)
            s = model.std(zb)
            nll = (((xb - m) / s) ** 2 / 2 + s.log()).sum(1) + 0.5 * x.shape[1] * math.log(2 * math.pi)
            loss = nll.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(xb)
        print(f"stage2 epoch {ep + 1}: nll {tot / len(x):.2f}", flush=True)

    torch.save(
        {
            "state": model.state_dict(),
            "std": a.std,
            "centers": c,
            "lambdas": lam,
            "zeta": getattr(model.std, "zeta", None),
            "s_min": a.s_min,
            "n": x.shape[1],
            "z_train": zmu,
            "y_train": y,
        },
        a.out,
    )
    print("saved", a.out)


if __name__ == "__main__":
    main()
