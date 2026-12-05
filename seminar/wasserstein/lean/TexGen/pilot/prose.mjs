// 試作：Lean から生成した主張（数学の層）に付ける日本語の層。
// ここに書くのはタイトルと，主張の前後の文だけ。数式による主張は書かない（書くと検証されない）。
export default [
  {
    label: "def:wp-coupling",
    env: "definition",
    title: "Coupling（Villani Def 1.1）",
    decl: "Wasserstein.Couplings",
    after: "$\\pi\\in\\Couplings(\\mu,\\nu)$ を $\\mu$ と $\\nu$ の \\textbf{coupling} という．二つの条件は，送り元の分布が $\\mu$，送り先の分布が $\\nu$ であることを表す．",
  },
  {
    label: "thm:wp-optimal-coupling-existence",
    env: "theorem",
    title: "$\\Wass_p$ の最適 coupling の存在（Villani Thm 4.1；pp.~43--45）",
    decl: "Wasserstein.optimal_coupling_exists",
  },
  {
    label: "thm:meas-disintegration",
    env: "theorem",
    title: "測度分解定理（接着補題で用いる形）",
    decl: "Wasserstein.disintegration",
    after: "1 を存在，2 を一意性という．",
  },
];
