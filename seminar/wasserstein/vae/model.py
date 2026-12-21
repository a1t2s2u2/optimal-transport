"""対角 Gaussian decoder をもつ VAE（第5章の可視化用）.

decoder 分布は mu_z = N(m(z), diag(sigma(z)^2)) で，パラメータ写像は F(z) = (m(z), sigma(z)).
第5章の曲率の公式は F が C^3 級であることを仮定するので，活性化関数は softplus と sigmoid だけを使う
（ReLU は使わない）．

標準偏差 sigma は二通り用意する．
- NetStd（既定）：sigma(z) = s_min + softplus(g(z)) をネットワーク g で学習する．データの内側で画素ごとに変化する．
- RBFStd：Arvanitidis--Hansen--Hauberg (ICLR 2018) と同じく RBF で精度を表す
    beta(z) = W phi(z) + zeta,   phi_k(z) = exp(-lambda_k |z - c_k|^2),   sigma(z) = beta(z)^{-1/2}．
  学習データから離れると sigma が大きくなるが，データの内側ではほとんど変化しない．
可視化では学習データのない領域を計算しないので，既定は NetStd とする．
"""

import gzip
import struct

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F_


def load_idx_images(path):
    with gzip.open(path, "rb") as f:
        _, n, rows, cols = struct.unpack(">IIII", f.read(16))
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(n, rows * cols).astype(np.float32) / 255.0


def load_idx_labels(path):
    with gzip.open(path, "rb") as f:
        _, n = struct.unpack(">II", f.read(8))
        return np.frombuffer(f.read(), dtype=np.uint8).astype(np.int64)


class Encoder(nn.Module):
    def __init__(self, n, d, h=512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, h), nn.Softplus(), nn.Linear(h, h // 2), nn.Softplus())
        self.mu = nn.Linear(h // 2, d)
        self.logvar = nn.Linear(h // 2, d)

    def forward(self, x):
        h = self.net(x)
        return self.mu(h), self.logvar(h)


class MeanDecoder(nn.Module):
    """m(z) ∈ (0,1)^n．softplus と sigmoid だけからなるので C^∞ 級．"""

    def __init__(self, n, d, h=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, h // 2), nn.Softplus(), nn.Linear(h // 2, h), nn.Softplus(), nn.Linear(h, n)
        )

    def forward(self, z):
        return torch.sigmoid(self.net(z))


class RBFStd(nn.Module):
    """sigma(z) = (W phi(z) + zeta)^{-1/2}．W >= 0 は softplus で保証する．"""

    def __init__(self, centers, lambdas, n, zeta):
        super().__init__()
        self.register_buffer("centers", centers)
        self.register_buffer("lambdas", lambdas)
        self.raw_w = nn.Parameter(torch.full((centers.shape[0], n), -2.0))
        self.zeta = zeta

    def forward(self, z):
        d2 = ((z[..., None, :] - self.centers) ** 2).sum(-1)
        phi = torch.exp(-self.lambdas * d2)
        beta = phi @ F_.softplus(self.raw_w) + self.zeta
        return beta.rsqrt()


class NetStd(nn.Module):
    """sigma(z) = s_min + softplus(g(z))．g は softplus のネットワークなので sigma は C^∞ 級で正．"""

    def __init__(self, n, d, s_min, h=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, h // 2), nn.Softplus(), nn.Linear(h // 2, h), nn.Softplus(), nn.Linear(h, n)
        )
        self.s_min = s_min

    def forward(self, z):
        return self.s_min + F_.softplus(self.net(z))


class GaussianVAE(nn.Module):
    def __init__(self, n=784, d=2):
        super().__init__()
        self.n, self.d = n, d
        self.encoder = Encoder(n, d)
        self.mean = MeanDecoder(n, d)
        self.std = None  # 第2段階で RBFStd を入れる

    def param_map(self, z):
        """パラメータ写像 F(z) = (m(z), sigma(z)) ∈ R^{2n}."""
        return torch.cat([self.mean(z), self.std(z)], dim=-1)
