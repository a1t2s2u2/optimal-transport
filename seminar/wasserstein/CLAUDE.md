## seminar/wasserstein

Wasserstein 距離の定義と距離性を扱う。Villani (2009) を主たる文献とし、
最適 coupling の存在定理を経て $W_p$ が距離であることを示す。
その後，$W_2$ を対角 Gaussian decoder の分布族に制限し，潜在空間の引き戻し計量と曲率を計算する（第4・5章）。

## 参考文献

- [Optimal Transport: Old and New, C. Villani (2009)](https://doi.org/10.1007/978-3-540-71050-9) — **主たる文献**。定義・記法・証明はこれに従う
- [Introduction to Riemannian Manifolds, J. M. Lee (2nd ed., GTM 176, 2018)](https://doi.org/10.1007/978-3-319-91755-9) — 第5章の Christoffel 記号・曲率テンソル（Ch.7）・Gauss 方程式（Ch.8）の定義と符号規約
- [Computational Optimal Transport, G. Peyré and M. Cuturi (Foundations and Trends in Machine Learning, 2019)](https://doi.org/10.1561/2200000073) — 第4章の Gaussian の $W_2$ の出典（§2.6 の注意 "Distance between Gaussians"。対角の場合に Bures 距離が $\norm{\sigma-\sigma'}$ になる）。翻訳は `seminar/cuturi/reference/translation/02_theoretical_foundations.tex`。注意の番号は未確認なので節と表題で引く
- Optimal Latent Transport, H. Roy and S. Hauberg (NeurIPS 2022 Workshop NeurReps) — decoder 分布上の Wasserstein 計量を潜在空間へ引き戻すという第5章の動機。著者公開の本文（https://www2.compute.dtu.dk/~sohau/papers/optimal2022/optimal_latent_transport2022.pdf，Extended Abstract）で確認済み。具体的に扱うのは画素ごとに独立な離散化 logistic decoder と 1 次元離散分布の $W_1$ の閉形式で，曲線長を分割和で近似して測地線を計算する。計量の明示は §5 で今後の課題とされている。対角 Gaussian を mean と std の積空間の多様体とみる見方は Eklund–Hauberg (2019) にあると同論文 §1 が述べる（未確認）
- [最適輸送理論とリッチ曲率, 桑江ほか (Encounter with Mathematics 第63回, 2015)](https://www.math.chuo-u.ac.jp/ENCwMATH/EwM63resume.pdf) — 日本語の解説、定義の補完（§1.4 が Wasserstein 距離）

参照 PDF は `reference/` にある（kuwae-etal-2015.pdf、Billingsley-2eme-edition.pdf［Prokhorov の出典 Th 5.1。著作権のため git 追跡対象外］）。
Villani の出版前草稿（2006年9月27日版）は `reference/villani-old-and-new-draft-2006-09-27.pdf` に保存してある。全文検索・通読・関連箇所の探索に利用する。入手元と版情報は `reference/README.md` を参照。
**定理・補題・定義・式・章節の番号、および引用ページ番号は、必ず正式版（2009）で確認したものを使う。** 草稿の番号やページを正式版のものとして引用しない。草稿で見つけた主張は、正式版の該当本文と照合してから引用する。正式版で未確認の対応は推測で補わず、未確認と明示する。草稿の検索結果だけで、正式版に記載がないとは判断しない。
Villani の該当ページのスキャンは `reference/old_and_new/pNNN.jpg` にある（**ファイル名＝印刷ページ番号**）。距離性までに対応するのは pp.11–12, 43–46, 49, 93–111 であり，ほかに Definition 1.1 の切り抜き `def1-1_coupling.jpg` がある。著作権のため git 追跡対象外。追加時も同じ命名にする。

## 記法

- **記号は原則として Villani (2009) に合わせる**。ただし記号の濫用は採用しない（例: Villani が積分域 $\mathcal{X}\times\mathcal{X}$ を $\int_{\mathcal{X}}$ と略す箇所は、正確に $\int_{\mathcal{X}\times\mathcal{X}}$ と書く）
- 文献間で定義が異なる場合は、最も一般的な定義を採用し、差異を注意として記載する
- 押し出し記法 $T_\sharp\mu$ は使わず、像測度 $\mu\circ T^{-1}$ と書く（定義箇所に文献との対応を注記済み）
- 座標射影を $\mathrm{pr}_1,\mathrm{pr}_{12}$ などと記号化しない。周辺分布または座標成分を集合上の等式で直接書く
- 空間記号は付録も含め Villani に合わせて calligraphy（$\mathcal{X},\mathcal{Y},\mathcal{Z}$）で書く。例外は抽象的な測度空間 $\Omega,\Omega'$、北別府の記号に合わせる Radon–Nikodym の節と対応する付録の $X$、および距離の公理の台集合 $M$（$P_p(\mathcal{X})$ 等にも適用するため中立の記号を維持）
- 弱収束は `\weakto`（$\rightharpoonup$）で書く。Villani / Billingsley は $\Rightarrow$ を使うが、含意と紛らわしいため採用しない（$\Rightarrow$ は含意専用）
- 定着した名称のない補題は、内容を説明する日本語タイトルを付ける
- Villani に対応する番号のあるブロックは、タイトルに `（Villani Thm 4.1）` の形で併記する（番号のない主張・本資料独自の補題には付けない）
- 記法の初出箇所には「記法 …」の注意を置く（例: $L_n\downarrow L^*$、$\norm{f}_{L^p(\mu)}$）
- 内積は北別府の資料に合わせて $(u,v)$ と書く。本編・付録ともに丸括弧で統一する
- 絶対連続性は零集合による定義を使う（Folland §3.2）。北別府 p.57 の ε–δ による定義との同値性は付録で証明する
- Radon–Nikodym の節と対応する付録の記号は北別府 pp.56–57 に合わせる。可測空間は $(X,\Sigma)$、基準測度は $\mu$、密度で表す測度は $\nu$、密度は $f=\d\nu/\d\mu$ とし、$\nu(A)=\int_Af\,\d\mu$ と書く。証明中の $\pi=\mu+\nu$ と補助関数 $h$ も原資料に合わせる。$h$ は $\pi$ に関する密度で、最終的な密度 $f$ とは区別する。測度分解に適用する際の記号との対応も明示する
- 測度分解では最新の発表ノート（2026-12-09 版，`note/発表 (Wasserstein)-12.jpg`〜`-20.jpg`。`-22.jpg` 以降は旧版）に合わせる。記号は $V_f(B)=\int_{K\times B}f\,\d\pi$，密度 $l_f=l_{f^+}-l_{f^-}$，$D$ 上の汎関数 $m_y$，延長した汎関数 $\widetilde{m}_y$，分解測度 $\lambda_y$，$F_f(y)=\int_K f\,\d\lambda_y$ と関数族 $\mathcal{H}$。存在の証明は $\mathcal{X}=K$ が compact な場合の Step 1–5（RN による $l_f$，(a) 線形性・(b) $l_1=1$・(c) 有界性，共通の零集合 $N$ と $\widetilde{m}_y$ の延長・正値性，RMK，$\mathcal{H}$ と極限の補題で $D\to C(K)\to$ 閉集合 $\to$ Borel 集合）までとし，一般の Polish 空間への拡張は北別府 Theorem 5.3.1 の証明に譲って省略する。一意性は一般の場合に証明する。証明はノートのように計算を別行立ての等式の連鎖で書き，各等号の根拠を右に添える

## 方針

- 前提知識と補助結果の証明は付録（`tex/foundations/`）にまとめ、本文から参照する。付録の証明をすべて発表で扱うことは想定しない
- $W_p$ は Villani (Definition 6.1) に合わせて $1\leq p<\infty$ のみ扱う（$W_\infty$ と $L^\infty$ 系の道具は導入しない）
- 最適 coupling の存在定理は Villani (2009) Theorem 4.1 をコスト $d^p$ に特殊化した形（Remark 4.2 にいう $a=b=0$ の場合）で示し、距離性（三角不等式・一致の公理）の証明に用いる。Lemma 4.3 も「$p$ 次輸送コストの下半連続性」に特殊化（$d^p$ は連続なので切り捨て $\min\{d^p,m\}$ ＋単調収束定理で自己完結。一般コスト・上半連続 $h$・$L^1$ 条件は置かない）。Lemma 4.4（輸送計画の tightness）は Villani どおり
- 第3章「測度分解定理」（`main/02_disintegration.tex`）に，測度分解定理とその準備となる二つの定理をまとめる。章内は「測度分解定理の主張 → Radon–Nikodym の定理 → Riesz–Markov–Kakutani の表現定理 → 測度分解定理の証明」の順とする。測度分解定理は北別府 Theorem 5.3.1 の構成に従い，Villani の接着補題で使う形の存在と本質的一意性を証明する。Radon–Nikodym は北別府 Theorem 4.6.1 の $L^2(\mu+\nu)$ による構成を $\nu\ll\mu$ の場合に適用し，Lebesgue 分解定理を独立に立てず Corollary 4.6.2 を直接示す。Riesz–Markov–Kakutani の主張は北別府 Theorem 5.2.5 の正の汎関数・確率測度の場合に限定し，証明は発表ノートの離散近似と Prokhorov による構成に従う。`01_wasserstein_metrics.tex` の接着補題から本章を参照する
- Riesz–Markov–Kakutani は発表ノート `note/発表 (Wasserstein)-10 2.jpg`〜`-12 2.jpg`（2026-11-18 版）の方針に従う。主張はノートどおり存在と一意性に限り，正則性は証明の後の注意に置く。記号はノートに合わせ，近似測度を $\mu_n$，表現測度を $\mu$ とする。有限個の開球の被覆から非負連続関数を距離で作り，その和を $1$ に正規化して離散確率測度を構成する。関数が正となる点での距離だけを用い，一般の分割の存在定理は前提にしない。Prokhorov は既知とする原稿の設定を用い，部分列は試験関数に依存せずに選ぶ。正則性は有限 Borel 測度について付録で独立に証明する。作用素ノルム・全変動ノルム・外測度による構成は導入しない。
- Radon–Nikodym の準備として実 Hilbert 空間版の Riesz–Fréchet の表現定理を本文で述べ，定義・証明と $L^2$ の完備性の証明は付録に置く。RN の証明は「和の測度に関する表示 → 基準測度に関する密度 → 一意性」の3段階とする。発表ノート `-08 2.jpg`〜`-09 2.jpg`（2026-11-18 版）に沿い，集合上の積分表示を任意の非負関数に拡張する議論を補題「密度による積分公式」として独立させ（指示関数・非負単関数・単調収束定理で証明），$w=1-h$ として適用して密度を作る。「密度による積分の書き換え」の系もこの補題から従う。この拡張には RN を用いず，$G_n$ による切り詰めは不要とする。$h$ の代表元を零集合上で修正し，$f(1-h)=h$ は $\pi$-a.e. の等式として用いる。一意性は補題「積分の一致による a.e. 一意性」（`lem:rn-ae-unique`，実数値の可積分関数について）として独立させ，RN の Step 3 と測度分解で参照する。
- 測度分解まわりで既知とするのは測度論の基本事項（可測性と積分の基本性質，単調収束定理，Dynkin の定理）と距離空間の基本事項。本文では二つの準備定理と測度分解の証明を軸とし，補助結果は付録の証明を参照する。$C(K)$ の可分性は有限個の球と明示的な連続関数による近似で示し，Stone–Weierstrass や一般の分割の定理を前提にしない。閉部分空間の Borel 集合の性質も付録で証明する
- Prokhorov の定理は証明なしで認める（ステートメントと引用元を明示。Villani Ch.4 / Billingsley 1999 Th 5.1, 5.2）。第2章の最適 coupling の存在証明に加え，第3章の Riesz–Markov–Kakutani でも再利用する。一つの確率測度の tightness の直接証明は付録の補足とし，本編の証明には組み込まない。Riesz–Markov–Kakutani は Prokhorov を使って示し，Hilbert 空間版の Riesz–Fréchet との違いを明記する
- 証明なしで認める標準定理はステートメントを明示して文献を挙げる
- 本編では Riesz–Fréchet を標準的な定理として直接使う。別リポジトリ `seminar` の定理番号や $L^p$ 双対表現を経由する説明は入れず，付録の証明も単独で読める形にする。参考にした資料との対応は `reference/README.md` に記録する

- 発表ノートの検証範囲と補足点は `reference/note-review-2026-11-11.md`（旧版）と `reference/note-review-2026-11-18.md`（準備定理と旧版の測度分解）、`reference/note-review-2026-11-25.md`（新版の測度分解）に記録する。`note/` の画像はコミットしない。

## Lean による検証（現在は紐付けを解除している）

- `lean/` に tex の旧版の Lean 4 + Mathlib による形式化が残っている（規約は `lean/README.md`）。2026-12-09 に tex との紐付けを解除した
- tex には `% lean:begin` … `% lean:end` の区間を置かず，数学の主張も証明も人が読みやすい文章で直接書く。区間の外に関係式を書かない旧規則は適用しない
- サイトに Lean の主張は表示しない（`site.config.mjs` に `lean` を設定しない）。`make wasserstein-lean` は tex の変更の条件にしない
- 紐付けを戻すときは，tex の各ブロックと Lean の宣言の対応（`lean/blueprint.mjs`，`lean/correspondence.lock.json`）を作り直す

## Gaussian decoder と潜在曲率（第4・5章）

- 第4章（`main/03_gaussian_w2.tex`）は $p=2$，$\mathcal{X}=\R^n$，対角 Gaussian に限り，$W_2^2=\norm{m-m'}^2+\norm{\sigma-\sigma'}^2$ を「任意の coupling に対する下界（Hölder）→ 共通の標準 Gaussian 変数による coupling で達成」の順に示す。続く節で，パラメータ写像 $\Phi$ の等距離性（族の平坦性），最適輸送写像と最適 coupling の一意性（Hölder の等号から），定速測地線（変位補間）を系として示す。Gaussian 分布は密度で定義し（1次元），対角 Gaussian はその直積で定義する。証明で使う「標準 Gaussian 測度の像測度」としての表示は補題（`lem:gw-affine-representation`，1次元の変数変換＋矩形での一致＋有限測度の一致定理）で示す。一般の共分散（Bures–Wasserstein）は注意で文献を挙げるに留める
- 第5章（`main/04_latent_curvature.tex`）は，decoder 分布 $\mu_z=\mathcal{N}(m(z),\operatorname{diag}(\sigma(z)^2))$ のパラメータ写像 $F=(m,\sigma)$ から $G=J_F^{\mathsf T}J_F$ を作り，微小な $W_2$ の二次展開，弦長と内在距離の区別（単射でない immersion の円周の例，曲線長＝$W_2$ の分割和の上限），Christoffel 記号・曲率・断面曲率，Gauss 方程式（$B_{ij}=(I-P)\partial_i\partial_jF$），正・零・負の曲率の例（$\sigma_1=c+\frac{\kappa}{2}((z^1)^2+\varepsilon(z^2)^2)$ の一つの例で $\varepsilon\in\{1,0,-1\}$）の順に進む。章を貫く主張は「平坦な対角 Gaussian 族の中に decoder が作る部分に曲率が生じる」。曲率次元条件（Lott–Sturm–Villani）や Otto calculus の曲率とは別物であることを注意で明記する。曲率は多様体論を経由せず座標で定義し，符号規約は Lee (2018) に合わせる
- 曲率の計算は Gauss 方程式（第二基本形式 $B_{ij}$）を主に使い，Christoffel 記号の微分による計算は定義に留める
- 内積は本資料の規約どおり $(u,v)$，引き戻し計量の内積は $(u,v)_G$ と書く
- 記号は第1〜3章に揃える：$\Wass_2$ はマクロで書き（見出し・定理名も），積分は積分域と変数を省略せず書き，測度は $\mu$ 系の文字（decoder 分布は $\mu_z$。第3章の compact 空間 $K$ と衝突させない），証明の段は `\textbf{Step 1. …．}`，主張の番号ごとの証明は「1 を示す．」と書く。座標・転置・$\delta_{ij}$・$o$ 記法は第5章冒頭の「記法」の注意で導入する
- 潜在空間の次元は機械学習の慣習に合わせて $d$ と書く（データ空間は Villani に合わせて $\R^n$）。距離 $d(x,y)$ と字が重なるが，第5章では距離関数 $d$ を使わず，内在距離は $d_G$ と書くので区別できる
- Villani への言及は Chapter 1（increasing rearrangement），Chapter 14（曲率の符号規約が Lee と逆：$\mathrm{Riem}(X,Y)=\nabla_Y\nabla_X-\nabla_X\nabla_Y+\nabla_{[X,Y]}$），Chapter 15（Otto calculus 冒頭の $W_2$ の表示），Chapter 7（距離空間の曲線の長さ（分割和の上限），定速測地線，変位補間），Part III（曲率次元条件）。いずれも草稿で確認した内容で，正式版（2009）のページ・式番号は未確認なので章単位で引く。Villani には Gaussian の $W_2$ の閉形式も Gauss 方程式もないため，主たる出典は Peyré–Cuturi と Lee とする

## サイト

- tex が source of truth。`make wasserstein-site` でサイトを生成する（生成物は追跡外）
- 定理番号は tex2md が章・節単位で振っている
- 変換エンジンは `tools/site/`（全セミナー共通）。このセミナー固有の設定は `site.config.mjs`
