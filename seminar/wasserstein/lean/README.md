# seminar/wasserstein/lean

Wasserstein セミナーの tex（`../tex/`）を Lean 4 + Mathlib で形式化したもの。
tex の論理に抜けがないことを機械的に確かめるために置く。**tex が source of truth** であり，
Lean は tex の主張と証明の構成をそのまま写す。

```sh
make wasserstein-lean   # リポジトリのルートで実行
```

検査の内容（`tools/lean-audit/audit.mjs`）：

1. tex の定義・定理・補題・命題・系・注意のラベルがすべて `blueprint.mjs` に載っている（古い対応も検出する）
2. 対応する Lean の宣言が存在し，docstring に `[tex: ラベル]` を含む
3. `lake build` が通る
4. 各宣言が標準の公理（`propext`, `Classical.choice`, `Quot.sound`）以外に依存しない。`sorry` と独自の `axiom` は使わない
5. tex で証明を付けた主張（kind `proof`）が，`blueprint.mjs` の `forbidden` に当たる Mathlib の定理を直接使わない
6. tex の主張・証明と Lean の主張が，`correspondence.lock.json` に記録した対応から変わっていない

検査の後，サイトに表示する Lean の主張を `statements.json` に書き出す（`make wasserstein-site` が読む）。

## 対応の固定（`correspondence.lock.json`）

各ブロックについて，tex の主張（環境の中身）・tex の証明（kind `proof` のみ）・Lean の主張（宣言の型と定義の本体）の
ハッシュを記録する。空白の違いは無視する。どれか一つでも記録と食い違うと検査は失敗し，
どのブロックの何が変わったかを表示する。

- tex だけを直した場合：Lean の主張がまだ tex と一致するかを確認する。合わなければ Lean を直す
- Lean だけを直した場合：tex の主張と一致するかを確認する
- tex の証明を直した場合：Lean の証明の構成を同じように直す

確認が済んだら，そのブロックだけ記録を更新する。

```sh
make wasserstein-lean-accept LABELS=lem:wp-plans-tight,thm:wp-optimal-coupling-existence
```

`--accept-all`（`node tools/lean-audit/audit.mjs seminar/wasserstein --accept-all`）は記録を作り直すときだけ使う。
Lean の整形の仕方を変えたときなど，主張が変わらないのにハッシュが変わる場合に限る。

## Lean から生成する tex の主張（`% lean:begin … % lean:end`）

tex のブロックの中に次の区間を置くと，その中身を Lean の宣言の主張から生成する（`TexGen/Render.lean`）。

```tex
\begin{theorem}{…}{wp-optimal-coupling-existence}
  % lean:begin Wasserstein.optimal_coupling_exists
  （生成した主張。手で編集しない）
  % lean:end
  この $\pi^*$ を $\Wass_p$ の\textbf{最適 coupling}という．
\end{theorem}
```

- 区間の中は数学の層で，`make wasserstein-texgen` が書き直す。`make wasserstein-lean` は区間が Lean から生成したものと
  一致することを検査する。Lean の主張を変えたら `make wasserstein-texgen` で tex を更新する
- 区間の外（同じブロックの中）は日本語の層で，人が書く。命名・言い換え・注釈だけを書き，数学の主張を書かない。
  `make wasserstein-lean` は，日本語の層の数式が関係記号（`=`，`\leq`，`\subset` など。`\in` と命名 `$S:=E$` は除く）や
  別行立てを含まないこと，生成部分に現れない記号を使わないことを検査する
- 変換器は対応表にない定数に出会うと失敗する（意味を黙って落とさない）。新しい定数を使う主張は，対応表を足してから区間にする
- **すべてのブロックの数学の主張を Lean から生成する**。区間をもたないブロックは日本語だけのブロック
  （記号の約束・文献の注意・命名だけの定義。`rem:wp-family-symbol`，`rem:wp-metric-references`，`def:wp-wasserstein-space`）で，
  `make wasserstein-lean` はその数式が関係記号・定義 `:=`・別行立てを含まないことを検査する。
  付録の基本概念（上限・下限，上極限，距離空間，開球，連続性，compact，Polish 空間，a.e.，各点収束，内積など）も，
  tex の文面どおりの Lean の定義（`Wasserstein/Foundations/Basic.lean` の `…Tex`）から生成し，
  Mathlib の概念との一致を橋渡しの定理（`isOpenTex_iff`，`aeTex_iff` など）で証明している
- **証明も Lean から生成する**。tex の証明の中に `% lean:begin Wasserstein.宣言名/段名` … `% lean:end` を置くと，
  Lean の証明の段（名前付きの `have`，`let`，`obtain` で得た仮定）の主張をその位置に生成する。入れ子の段は
  `宣言名/段名/内側の段名` と書く。`let` は「\[ … := … \] と定める．」と定義の形で書く。`_` で始まる名前は補助的な段で，tex には現れない
  - 証明が参照する宣言の最上位の段は，すべて Lean と同じ順で tex の証明に現れなければならない（段の抜けを検査する）。
    一つの宣言に二つの tex の証明が対応する場合は，宣言を分ける（例：`disintegration_exists` と `disintegration_unique`）
  - 段の間の日本語（「単調収束定理より」など）は日本語の層で，主張と同じ規則（関係記号を書かない，生成部分にない記号を使わない）に従う。
    記号は，証明の段と，証明の持ち主のブロック（`[定理~\ref{X}の証明]` なら X，そうでなければ直前のブロック）の主張に現れるものに限る
  - すべての証明が段をもつ。段のない証明が残っていると `make wasserstein-texgen` は失敗する（`TEXGEN_LIST=1` で一覧を表示する）
- tex の証明と Lean の証明の構成の対応は，ハッシュで固定し，確認して記録する（段の文面も対応の一部）
- σ-代数は，位相をもつ空間では $\Borel(\mathcal{X})$，抽象的な可測空間では Radon–Nikodym の節の $(X,\Sigma)$，付録の $(\Omega,\mathcal{A})$ の記号で書く

## サイトでの表示

`site.config.mjs` の `lean` を設定すると，サイトの各ブロックの下に kind の印と，
Lean のソースから切り出した主張（折りたたみ）を表示する。`section` の `variable` で与えた仮定も含む
省略なしの型も併せて表示する。表示は検証済みの Lean から自動生成するので，手で書き写した主張とずれることはない。

## 方針

- **主張**：tex の定義（$C_b$，弱収束，tight，coupling，$\mathcal{P}_p$，$W_p$，π-系・λ-系，絶対連続性，集合への距離）は
  Mathlib の定義で代用せず，`Wasserstein/Defs.lean` で文面どおりに定義する。
- **証明**：tex で証明を付けた主張（kind `proof`）は，tex と同じ構成（同じ中間対象・同じ手順・同じ引用先）で証明し，
  手順をコメントで示す。tex が引用するブロックは，対応する Lean の補題を使う。
  Radon–Nikodym，Riesz–Markov–Kakutani，測度分解，Riesz–Fréchet，$L^2$ の完備性，$C(K)$ の可分性，正則性，
  一致定理，有界収束定理，変数変換公式などの Mathlib 版は `forbidden` で使用を禁じている。
- **既知とする定理**（kind `known`）：tex で証明なしに認める標準定理（Prokhorov，単調収束定理，Dynkin，
  Hölder，Minkowski，直積と Tonelli など）は，tex の主張の形で述べ，**Mathlib の証明から導く**。
  `axiom` は一つも置かない。
- **形式化の対象がないもの**（kind `none`）：記号の注意と文献との対応の注意だけ。理由を `blueprint.mjs` に書く。

## tex との対応の規約

| tex | Lean |
|---|---|
| Polish 空間 $\mathcal{X}$ | `[MetricSpace X] [CompleteSpace X] [SeparableSpace X]` |
| Borel σ-代数 | `[MeasurableSpace X] [BorelSpace X]` |
| 直積の距離（max 距離） | Mathlib の `Prod` の距離 |
| $\mathcal{X}\times\mathcal{Y}$ の Borel σ-代数 | Mathlib の直積 σ-代数（可分なら一致：`borel_product`） |
| 非負関数の積分（値は $[0,\infty]$） | `∫⁻`（`lintegral`）。実数値の非負関数は `ENNReal.ofReal` を通す |
| $W_p(\mu,\nu)$ | `Wp`（$[0,\infty]$ に値を取る下限）と，その実数値 `W` |
| 像測度 $\mu\circ T^{-1}$ | `Measure.map T μ` |
| $\delta_x$ | `Measure.dirac x` |
| $L^2(\pi)$ | `Lp ℝ 2 π` |
| $C(K)$，$\|f\|_\infty$ | `C(K, ℝ)` とその上限ノルム |
| $\mu$-a.e. | `∀ᵐ x ∂μ`（tex は例外集合の可測性を要請する。可測関数についての主張では同じ意味） |

主張の一般性が tex と異なる箇所（いずれも tex の主張を含む）：

- `bounded_convergence`，`measure_eq_of_piSystem` などは，tex の距離空間・Borel の設定より一般の可測空間で述べる。
- `disintegration_compact`（`lem:dis-compact`）は $K\times\mathcal{Y}$ の直積 σ-代数上の測度について述べる。
  $K$ は compact 距離空間で第2可算なので，$\mathcal{Y}$ が可分でなくても直積 σ-代数は Borel σ-代数と一致する。
- `product_tonelli` の Tonelli の定理は $[0,\infty]$ に値を取る関数について述べる。

## tex の構成から外れる箇所

- 列の弱収束のみ形式化し，弱位相（`def:meas-weak-convergence` の後半）は形式化しない。
- 有限個の直積（`thm:meas-product` の末尾）は，2因子の直積の繰り返しとして使う。

## 依存関係

Lean のファイル順は tex の章順と一部異なる。接着補題は第3章の測度分解定理を用いるので，
`Ch2/Metric.lean`（距離性）は `Ch3/Disintegration.lean` の後に置く。

```
Defs → Foundations/{Metric, Measure, Weak, Inequalities, Hilbert, Product, DisintegrationPrep}
     → Ch2/{Definition, Existence} → Ch3/{RadonNikodym, RMK, Disintegration} → Ch2/Metric
```

## Mathlib の版

`lake-manifest.json` で Mathlib を `v4.36.0`（commit `fc4f59e`）に固定する。更新するときは
`lake update` の後に `lake exe cache get` を実行し，`make wasserstein-lean` が通ることを確かめてからコミットする。

## 注意：Prokhorov の定理と Riesz–Markov–Kakutani

tex は Prokhorov の定理を認めて Riesz–Markov–Kakutani を証明する。Mathlib の Prokhorov の証明は
Mathlib 版の Riesz–Markov–Kakutani を内部で用いるが，これは Mathlib 内で独立に証明されたものであり，
循環論法にはならない。本形式化の RMK の証明（`riesz_markov_kakutani`）自身は，tex どおり離散近似と
Prokhorov の定理（`prokhorov`）だけを用い，Mathlib 版の RMK を直接は使わない（`forbidden` で検査する）。
