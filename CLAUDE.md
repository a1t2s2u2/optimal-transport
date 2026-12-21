## リポジトリ概要

最適輸送のセミナー資料（tex / site）と関連ツールを管理するリポジトリ。

- `seminar/cuturi/` — Peyré–Cuturi _Computational Optimal Transport_ に基づく資料（詳細は `seminar/cuturi/CLAUDE.md`）
- `seminar/wasserstein/` — Wasserstein 距離の定義と距離性，Gaussian decoder の潜在曲率（詳細は `seminar/wasserstein/CLAUDE.md`）
- `seminar/quantum-ot/` — 有限次元の量子最適輸送と量子 $W_1$ の距離性（詳細は `seminar/quantum-ot/CLAUDE.md`）
- `tools/site/` — tex から Web サイトを生成するエンジン（全セミナー共通。詳細は `tools/site/README.md`）
- `tools/notation/` — tex の記法と文章構成の検査（全セミナー共通。詳細は `tools/notation/README.md`）
- `tools/lean-audit/` — tex と Lean 形式化の対応の検査（詳細は `seminar/wasserstein/lean/README.md`）

## セミナー方針（共通）

- 未定義の用語や概念は、必ず定義し、出典を明示する
- 一般的ではない用語や記法は勝手に使わない
- 記法は現代的な標準（Villani / Peyré–Cuturi）に従う
- 数学書の記述スタイルを遵守する

## ビルド

- tex を変更したら、対応するサイトのビルドまで実施する（`make cuturi-site` / `make wasserstein-site` / `make quantum-ot-site`）
- サイト生成のコードは `tools/site/` の 1 か所だけ。セミナーごとにコピーを作らない
- セミナー固有の設定は `seminar/<名前>/site.config.mjs` に書く
- MathJax のマクロは `tex/preamble.tex` から自動抽出される。設定に書き写さない
- 記法の検査は `make wasserstein-lint`。セミナー固有の禁止記法は `site.config.mjs` の `notation` に書く
- wasserstein の Lean 形式化は現在 tex との紐付けを解除している（`seminar/wasserstein/CLAUDE.md`）。tex の変更に `make wasserstein-lean` は要求しない

## Git 運用

- 発表日 `feat/MMDD` ブランチを作成し、`main` にマージする。適宜 `feat/MMDD` からブランチを切って作業する
- コミットメッセージは `prefix: 日本語` 形式（例 `fix: …`, `docs: …`）
- コミット / PR に co-authored-by や ClaudeCode は記載しない
