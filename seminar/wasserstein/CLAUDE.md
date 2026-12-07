## seminar/wasserstein

Wasserstein 距離の定義と距離性を扱う。Villani (2009) を主たる文献とし、
最適 coupling の存在定理を経て $W_p$ が距離であることを示す。

## 参考文献

- [Optimal Transport: Old and New, C. Villani (2009)](https://doi.org/10.1007/978-3-540-71050-9) — **主たる文献**。定義・記法・証明はこれに従う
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
- 測度分解では最新の発表ノート（2026-11-25 版，`note/発表 (Wasserstein)-12.jpg`〜`-21.jpg`）に合わせて、密度を $l_f$、延長した汎関数を $m_y$、分解測度を $\lambda_y$ とする。compact な場合は $\mathcal{X}=K$ と書き、可算稠密集合 $S$ と $1$ の有理係数の有限線形結合を $D$ とする。$l_f$ の性質は (a) 線形性・(b) $l_1=1$・(c) 有界性の3つとし、各点への戻しは補題「積分の比較による各点評価」に一本化する（背理法で使う集合の Borel 可測性を明記）。正値性は $m_y(1)=1$ と $|m_y(f)|\leq\|f\|_\infty$ から示し、最大・最小で閉じる構成は用いない。$m_y(f)=l_f(y)$ を共通の零集合の外で直接使うのは $f\in D$ に限り、一般の連続関数へは一様近似で可測性と積分公式を延長する。一意性は新版どおり定理の主張に含める。接着補題・付録・概念図でも分解測度の記号を揃える。原資料との記号・定理の範囲・証明の相違は `reference/README.md` に記録し、別証明や補足証明を原資料の証明と混同しない

## 方針

- 前提知識と補助結果の証明は付録（`tex/foundations/`）にまとめ、本文から参照する。付録の証明をすべて発表で扱うことは想定しない
- $W_p$ は Villani (Definition 6.1) に合わせて $1\leq p<\infty$ のみ扱う（$W_\infty$ と $L^\infty$ 系の道具は導入しない）
- 最適 coupling の存在定理は Villani (2009) Theorem 4.1 をコスト $d^p$ に特殊化した形（Remark 4.2 にいう $a=b=0$ の場合）で示し、距離性（三角不等式・一致の公理）の証明に用いる。Lemma 4.3 も「$p$ 次輸送コストの下半連続性」に特殊化（$d^p$ は連続なので切り捨て $\min\{d^p,m\}$ ＋単調収束定理で自己完結。一般コスト・上半連続 $h$・$L^1$ 条件は置かない）。Lemma 4.4（輸送計画の tightness）は Villani どおり
- 第3章「測度分解定理」（`main/02_disintegration.tex`）に，測度分解定理とその準備となる二つの定理をまとめる。章内は「測度分解定理の主張 → Radon–Nikodym の定理 → Riesz–Markov–Kakutani の表現定理 → 測度分解定理の証明」の順とする。測度分解定理は北別府 Theorem 5.3.1 の構成に従い，Villani の接着補題で使う形の存在と本質的一意性を証明する。Radon–Nikodym は北別府 Theorem 4.6.1 の $L^2(\mu+\nu)$ による構成を $\nu\ll\mu$ の場合に適用し，Lebesgue 分解定理を独立に立てず Corollary 4.6.2 を直接示す。Riesz–Markov–Kakutani の主張は北別府 Theorem 5.2.5 の正の汎関数・確率測度の場合に限定し，証明は発表ノートの離散近似と Prokhorov による構成に従う。`01_wasserstein_metrics.tex` の接着補題から本章を参照する
- Riesz–Markov–Kakutani は発表ノート `note/発表 (Wasserstein)-10 2.jpg`〜`-12 2.jpg`（2026-11-18 版）の方針に従う。主張はノートどおり存在と一意性に限り，正則性は証明の後の注意に置く。記号はノートに合わせ，近似測度を $\mu_n$，表現測度を $\mu$ とする。有限個の開球の被覆から非負連続関数を距離で作り，その和を $1$ に正規化して離散確率測度を構成する。関数が正となる点での距離だけを用い，一般の分割の存在定理は前提にしない。Prokhorov は既知とする原稿の設定を用い，部分列は試験関数に依存せずに選ぶ。正則性は有限 Borel 測度について付録で独立に証明する。作用素ノルム・全変動ノルム・外測度による構成は導入しない。
- Radon–Nikodym の準備として実 Hilbert 空間版の Riesz–Fréchet の表現定理を本文で述べ，定義・証明と $L^2$ の完備性の証明は付録に置く。RN の証明は「和の測度に関する表示 → 基準測度に関する密度 → 一意性」の3段階とする。発表ノート `-08 2.jpg`〜`-09 2.jpg`（2026-11-18 版）に沿い，集合上の積分表示を任意の非負関数に拡張する議論を補題「密度による積分公式」として独立させ（指示関数・非負単関数・単調収束定理で証明），$w=1-h$ として適用して密度を作る。「密度による積分の書き換え」の系もこの補題から従う。この拡張には RN を用いず，$G_n$ による切り詰めは不要とする。$h$ の代表元を零集合上で修正し，$f(1-h)=h$ は $\pi$-a.e. の等式として用いる。一意性は補題「積分の一致による a.e. 一意性」（`lem:rn-ae-unique`，実数値の可積分関数について）として独立させ，RN の Step 3 と測度分解で参照する。
- 測度分解まわりで既知とするのは測度論の基本事項（可測性と積分の基本性質，単調収束定理，Dynkin の定理）と距離空間の基本事項。本文では二つの準備定理と測度分解の証明を軸とし，補助結果は付録の証明を参照する。$C(K)$ の可分性は有限個の球と明示的な連続関数による近似で示し，Stone–Weierstrass や一般の分割の定理を前提にしない。閉部分空間の Borel 集合の性質も付録で証明する
- Prokhorov の定理は証明なしで認める（ステートメントと引用元を明示。Villani Ch.4 / Billingsley 1999 Th 5.1, 5.2）。第2章の最適 coupling の存在証明に加え，第3章の Riesz–Markov–Kakutani と一般の Polish 空間への拡張でも再利用する。一つの確率測度の tightness の直接証明は付録の補足とし，本編の証明には組み込まない。Riesz–Markov–Kakutani は Prokhorov を使って示し，Hilbert 空間版の Riesz–Fréchet との違いを明記する
- 証明なしで認める標準定理はステートメントを明示して文献を挙げる
- 本編では Riesz–Fréchet を標準的な定理として直接使う。別リポジトリ `seminar` の定理番号や $L^p$ 双対表現を経由する説明は入れず，付録の証明も単独で読める形にする。参考にした資料との対応は `reference/README.md` に記録する

- 発表ノートの検証範囲と補足点は `reference/note-review-2026-11-11.md`（旧版）と `reference/note-review-2026-11-18.md`（準備定理と旧版の測度分解）、`reference/note-review-2026-11-25.md`（新版の測度分解）に記録する。`note/` の画像はコミットしない。

## Lean による検証

- `lean/` に tex の Lean 4 + Mathlib による形式化を置く（方針と対応の規約は `lean/README.md`）。**tex の変更は `make wasserstein-lean` が通ることを条件とする**
- tex のブロック（ラベル）と Lean の宣言の対応は `lean/blueprint.mjs` に書く。ブロックを追加・削除・改名したら対応表も更新する
- tex の主張・証明と Lean の主張のハッシュを `lean/correspondence.lock.json` で固定している。片方だけ変えると `make wasserstein-lean` が `[要確認]` で失敗する。対応（証明なら構成）を確認して両方を揃えてから，`make wasserstein-lean-accept LABELS=…` でそのブロックだけ記録を更新する。確認せずに `--accept-all` で通さない
- `% lean:begin 宣言名` … `% lean:end` の区間は Lean の主張から生成する。手で編集せず，Lean を直して `make wasserstein-texgen` で更新する。区間の外には命名・言い換えだけを書き，数学の主張を書かない（`lean/README.md`）
- 主張は tex の文面どおりに写し，Lean の都合で変えない。tex で証明した主張は tex と同じ構成で証明し，`forbidden` に当たる Mathlib の定理で代用しない
- tex で証明なしに認める定理（Prokhorov など）は Mathlib の証明から導く。`axiom` と `sorry` は置かない
- Lean で主張の誤りや論理の抜けが見つかったら，Lean 側で回避せず tex を直す
- Mathlib は `lean/lake-manifest.json` で版を固定する

## サイト

- tex が source of truth。`make wasserstein-site` でサイトを生成する（生成物は追跡外）
- 定理番号は tex2md が章・節単位で振っている
- 変換エンジンは `tools/site/`（全セミナー共通）。このセミナー固有の設定は `site.config.mjs`
