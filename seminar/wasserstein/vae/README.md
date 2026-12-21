# 対角 Gaussian decoder の VAE（第5章の可視化）

サイトの「可視化」ページ（`static/lab/`）のデータを作るコード。

```sh
# MNIST の train-images-idx3-ubyte.gz と train-labels-idx1-ubyte.gz を置いたディレクトリを指定する
python3 seminar/wasserstein/vae/train.py --mnist <dir> --out <ckpt.pt>
python3 seminar/wasserstein/vae/analyze.py --ckpt <ckpt.pt> --out seminar/wasserstein/static/lab/data
```

- `model.py`：潜在次元 $d=2$，$n=784$ の VAE。平均 $m(z)$ は softplus と sigmoid のネットワーク（$C^\infty$ 級）。
  標準偏差は RBF で精度を表し $\sigma(z)=(W\varphi(z)+\zeta)^{-1/2}$ とする（Arvanitidis–Hansen–Hauberg, ICLR 2018）。
  学習データから離れると $\sigma\to\zeta^{-1/2}$ になる
- `train.py`：第1段階で $\sigma$ を定数に固定して平均と encoder を ELBO で学習し，第2段階で平均を固定して RBF の重み $W$ を学習する
- `analyze.py`：潜在平面を 120×120 のセルに分け，**学習データの符号化が 3 点以上入るセルの中心だけ**で計算する（データのない領域は decoder の外挿なので計算しない。サイトでもセルの間を補間せず，計算した点だけを描く）。第5章の公式どおり $G=J_F^{\mathsf T}J_F$，$B_{ij}=(I-P)\partial_i\partial_jF$，Gauss 方程式で $\mathcal{K}$ を計算する（`torch.func` の自動微分，float64）。
  測地線は離散エネルギー $N\sum_k\norm{F(c_{k+1})-F(c_k)}^2=N\sum_kW_2(\mu_{c_k},\mu_{c_{k+1}})^2$ を端点固定で最小化して求め，長さは分割和 $\sum_kW_2$ で測る
- 依存：PyTorch，NumPy，Pillow（torchvision は使わない）。乱数の種は固定してあるが，環境により結果は少し変わる
