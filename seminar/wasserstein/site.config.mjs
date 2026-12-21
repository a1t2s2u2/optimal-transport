// Wasserstein 距離セミナーのサイト設定。
// 変換エンジン本体は tools/site/。ここにはこのセミナー固有の情報だけを置く。
// 数式マクロは tex/preamble.tex から自動抽出されるので、ここに書き写す必要はない。

import { gluingDiagram } from "./site-demos.mjs";

export default {
  // --- 表示 ---
  title: "Wasserstein 距離",
  logo: "OT",
  siteName: "Wasserstein 距離セミナー",
  landingTitle: "Wasserstein 距離",
  landingSubtitle: "定義から距離性の証明，測度分解定理，Gaussian decoder の潜在曲率まで",
  landingFooter: "参考文献: Villani (2009), 桑江ほか (2015), Peyré–Cuturi (2019), Lee (2018), Roy–Hauberg (2022)",
  landingLinks: [
    {
      href: "lab/index.html",
      title: "可視化：学習した VAE の潜在空間の曲率",
      description: "MNIST で学習した対角 Gaussian decoder の VAE について，引き戻し計量・Gauss 曲率・W₂ 測地線を計算し，3 次元で回転して見る",
    },
  ],
  appendixHeading: "付録：前提知識と補足証明",
  appendixSubheading: "既知として用いる定理の主張と補助結果の証明．必要な箇所を本編から参照する．",

  // --- 章立て（tex は tex/ からの相対パス、md は site/content/ に出る）---
  chapters: [
    {
      tex: "main/00_introduction.tex",
      md: "00-introduction.md",
      id: "introduction",
      group: "main",
      nav: "導入",
      eyebrow: "1. Introduction",
      title: "導入",
    },
    {
      tex: "main/01_wasserstein_metrics.tex",
      md: "01-wasserstein-metrics.md",
      id: "wasserstein-metrics",
      group: "main",
      nav: "Wₚ の距離性",
      eyebrow: "2. The Metric Wₚ",
      title: "Wasserstein 距離 Wₚ",
    },
    {
      tex: "main/02_disintegration.tex",
      md: "02-disintegration.md",
      id: "disintegration",
      group: "main",
      nav: "測度分解定理",
      eyebrow: "3. Disintegration",
      title: "測度分解定理",
    },
    {
      tex: "main/03_gaussian_w2.tex",
      md: "03-gaussian-w2.md",
      id: "gaussian-w2",
      group: "main",
      nav: "Gaussian の W₂",
      eyebrow: "4. W₂ between Gaussians",
      title: "Gaussian 分布の間の W₂",
    },
    {
      tex: "main/04_latent_curvature.tex",
      md: "04-latent-curvature.md",
      id: "latent-curvature",
      group: "main",
      nav: "潜在空間の曲率",
      eyebrow: "5. Latent Curvature",
      title: "Gaussian decoder が定める潜在空間の曲率",
    },
    {
      tex: "foundations/00_preliminaries.tex",
      md: "A0-preliminaries.md",
      id: "found-preliminaries",
      group: "appendix",
      nav: "距離空間と測度",
      eyebrow: "付録 A. Metric Spaces & Measures",
      title: "距離空間と測度の準備",
    },
  ],

  demos: {
    gluing: gluingDiagram,
  },

  // --- 記法の検査（tools/notation）。禁止する書き方と、その代わり ---
  notation: {
    forbidden: [
      { pattern: /\\phi(?![a-zA-Z])/, use: "\\varphi", why: "φ の字形を統一する" },
      { pattern: /\\epsilon(?![a-zA-Z])/, use: "\\varepsilon", why: "ε の字形を統一する" },
      {
        pattern: /\\su[bp]seteq(?![a-zA-Z])/,
        use: "\\subset / \\supset",
        why: "Villani に合わせ ⊂ を等号込みで使う（Villani (2009) p.44 Lemma 4.4）",
      },
      { pattern: /_\{?\\(?:sharp|#)/, use: "\\mu\\circ T^{-1}", why: "押し出し記法は使わず像測度で書く" },
      { pattern: /\\mathrm\{pr\}/, use: "周辺分布・座標成分の直接の記述", why: "座標射影を記号化しない" },
      {
        pattern: /_\{?[A-Za-z0-9]+\}?\s*\\Rightarrow/,
        use: "\\weakto",
        why: "\\Rightarrow は含意専用．弱収束には使わない",
      },
      { pattern: /[、。]/, use: "，．", why: "句読点を統一する" },
    ],
  },
};
