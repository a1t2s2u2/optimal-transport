// tex のブロック（ラベル）と Lean の宣言の対応表。
//
// kind:
//   def    — tex の定義。Lean では文面どおりに定義する（Mathlib の定義で代用するときは理由を書く）
//   proof  — tex で証明を付けた主張。Lean でも tex と同じ構成で証明する。
//            禁止パターン（forbidden）に当たる Mathlib の定理を直接使ってはならない
//   known  — tex で証明なしに認める標準定理。Lean では Mathlib の証明から導く（axiom は置かない）
//   none   — 形式化の対象がないブロック（記号の注意，Mathlib の基本概念そのもの等）。reason に理由を書く
//
// 検査は tools/lean-audit/audit.mjs（make wasserstein-lean）。

export default {
  tex: ["../tex/main", "../tex/foundations"],

  // proof の宣言から（known を除いて）辿れる範囲で，直接使ってはならない Mathlib の定数名（部分一致）。
  // tex で証明している定理の Mathlib 版を使うと，tex の証明を検証したことにならないため。
  forbidden: [
    // Radon–Nikodym・Lebesgue 分解・密度（thm:meas-radon-nikodym, lem:rn-integral-formula）
    "rnDeriv", "LebesgueDecomposition", "withDensity", "SignedMeasure",
    // Riesz–Markov–Kakutani（thm:meas-riesz-representation）
    "RealRMK", "rieszMeasure", "RieszMarkovKakutani", "rieszContent",
    // 測度分解・核の合成（thm:meas-disintegration, thm:meas-kernel-composition）
    "ProbabilityTheory.",
    // Riesz–Fréchet・射影定理（thm:rn-hilbert-riesz）
    "toDual", "exists_norm_eq_iInf_of_complete", "orthogonalProjection", "starProjection",
    // L² の完備性（lem:rn-l2-complete）
    "MeasureTheory.Lp.instCompleteSpace", "MeasureTheory.Lp.completeSpace",
    "MeasureTheory.Lp.cauchy", "MeasureTheory.Lp.ae_tendsto_of_cauchy",
    "MeasureTheory.Lp.memLp_of_cauchy", "MeasureTheory.Lp.tendsto_Lp_of_tendsto",
    // C(K) の可分性（thm:meas-ck-separable）
    "ContinuousMap.instSeparableSpace", "SecondCountableSpace", "separatesPoints", "polynomialFunctions",
    "StoneWeierstrass", "ContinuousMap.secondCountableTopology",
    // 正則性（lem:meas-compact-regular）
    "InnerRegular", "OuterRegular", "Measure.Regular", "WeaklyRegular", "innerRegular", "outerRegular",
    // Dynkin・一致定理（thm:meas-uniqueness は thm:meas-pi-lambda から示す）
    "induction_on_inter", "DynkinSystem", "ext_of_generate_finite", "ext_of_generateFrom_of",
    "FiniteSpanningSetsIn.ext", "ext_iff_of_generateFrom",
    // 優収束定理（thm:meas-bounded-convergence は単調収束定理から示す）
    "dominated_convergence", "tendsto_integral_filter_of_dominated", "tendsto_integral_of_",
    // 有界連続関数による判定（thm:meas-cb-determines）
    "ext_of_forall_integral", "ext_of_forall_lintegral", "HasOuterApproxClosed", "thickenedIndicator",
    // 集合への距離（lem:meas-distance-to-set）
    "infDist", "infEdist", "infNndist",
    // 変数変換公式（lem:meas-change-of-variables）
    "lintegral_map", "integral_map", "integrable_map_measure", "setLIntegral_map",
    // tightness・Prokhorov（thm:meas-prokhorov は known の橋渡しでのみ使う）
    "TightMeasureSet", "isTightMeasureSet", "Prokhorov", "isCompact_closure_of_isTight",
    // 可算生成（lem:meas-countable-generator）
    "MeasurableSpace.CountablyGenerated", "MeasurableSpace.countablyGenerated", "countableGeneratingSet",
  ],

  entries: {
    // ---- 第2章 ----
    "def:wp-p-space": { lean: ["Wasserstein.PpOn", "Wasserstein.PpOn_eq", "Wasserstein.Pp", "Wasserstein.moment"], kind: "def" },
    "lem:wp-p-indep": { lean: ["Wasserstein.moment_finite_iff"], kind: "proof" },
    "def:wp-coupling": { lean: ["Wasserstein.CouplingsOn", "Wasserstein.CouplingsOn_eq", "Wasserstein.Couplings"], kind: "def" },
    "def:wp-wasserstein": { lean: ["Wasserstein.WpOn", "Wasserstein.WpOn_eq", "Wasserstein.Wp", "Wasserstein.W", "Wasserstein.cost"], kind: "def" },
    "rem:wp-welldef": { lean: ["Wasserstein.dist_spec"], kind: "proof" },
    "lem:wp-finite": { lean: ["Wasserstein.Wp_lt_top"], kind: "proof" },
    "lem:wp-cost-lsc": { lean: ["Wasserstein.cost_lsc"], kind: "proof" },
    "rem:wp-family-symbol": { kind: "none", reason: "記号の注意のみ" },
    "lem:wp-plans-tight": { lean: ["Wasserstein.plans_tight"], kind: "proof" },
    "thm:wp-optimal-coupling-existence": { lean: ["Wasserstein.optimal_coupling_exists"], kind: "proof" },
    "lem:wp-gluing": { lean: ["Wasserstein.gluing"], kind: "proof" },
    "prop:wp-diagonal-coupling": { lean: ["Wasserstein.diagonal_coupling"], kind: "proof" },
    "prop:wp-metric": { lean: ["Wasserstein.W_isMetric"], kind: "proof" },
    "def:wp-wasserstein-space": {
      lean: ["Wasserstein.wassersteinSpace", "Wasserstein.wassersteinSpace_dist"], kind: "def",
    },
    "rem:wp-metric-references": { kind: "none", reason: "文献との対応の注意のみ" },

    // ---- 第3章 ----
    "thm:meas-disintegration": { lean: ["Wasserstein.disintegration"], kind: "proof" },
    "thm:rn-hilbert-riesz": { lean: ["Wasserstein.hilbert_riesz"], kind: "proof" },
    "def:meas-absolute-continuity": { lean: ["Wasserstein.AbsCont"], kind: "def" },
    "thm:meas-radon-nikodym": {
      lean: ["Wasserstein.radon_nikodym", "Wasserstein.ae_eq_of_setIntegral_eq"], kind: "proof",
    },
    "lem:rn-integral-formula": { lean: ["Wasserstein.integral_formula"], kind: "proof" },
    "lem:rn-pointwise-bound": { lean: ["Wasserstein.pointwise_bound"], kind: "proof" },
    "cor:rn-density-integral": { lean: ["Wasserstein.density_integral"], kind: "proof" },
    "thm:meas-riesz-representation": { lean: ["Wasserstein.riesz_markov_kakutani"], kind: "proof" },
    "lem:dis-compact": { lean: ["Wasserstein.disintegration_compact"], kind: "proof" },

    // ---- 付録 ----
    "def:meas-sup-inf": {
      lean: ["Wasserstein.IsUpperBoundTex", "Wasserstein.BddAboveTex", "Wasserstein.IsSupTex", "Wasserstein.sup_exists", "Wasserstein.supTex", "Wasserstein.supTex_spec", "Wasserstein.IsLowerBoundTex", "Wasserstein.BddBelowTex", "Wasserstein.IsInfTex", "Wasserstein.inf_exists", "Wasserstein.infTex", "Wasserstein.infTex_spec"],
      kind: "def",
    },
    "def:meas-limsup": { lean: ["Wasserstein.limsupTex", "Wasserstein.liminfTex", "Wasserstein.limsup_spec"], kind: "def" },
    "rem:meas-real-facts": { lean: ["Wasserstein.real_facts"], kind: "known" },
    "def:meas-metric-space": { lean: ["Wasserstein.IsMetricTex", "Wasserstein.isMetricTex_dist"], kind: "def" },
    "def:meas-open-ball": { lean: ["Wasserstein.ballTex", "Wasserstein.IsOpenTex", "Wasserstein.IsClosedTex"], kind: "def" },
    "def:meas-continuous-compact": { lean: ["Wasserstein.ContinuousTex", "Wasserstein.IsCompactTex"], kind: "def" },
    "def:meas-polish": {
      lean: ["Wasserstein.DenseTex", "Wasserstein.SeparableTex", "Wasserstein.CauchySeqTex", "Wasserstein.CompleteTex", "Wasserstein.PolishTex"],
      kind: "def",
    },
    "rem:meas-compact-facts": {
      lean: ["Wasserstein.compact_closed", "Wasserstein.compact_closed_subset", "Wasserstein.compact_union", "Wasserstein.compact_prod", "Wasserstein.compact_extreme", "Wasserstein.compact_uniform", "Wasserstein.compact_iff_seq", "Wasserstein.compact_polish"],
      kind: "known",
    },
    "lem:meas-distance-to-set": { lean: ["Wasserstein.distToSetOn", "Wasserstein.distToSetOn_eq", "Wasserstein.distToSet", "Wasserstein.distToSet_spec"], kind: "proof" },
    "lem:meas-closed-approx": { lean: ["Wasserstein.closed_approx"], kind: "proof" },
    "rem:meas-dirac": { lean: ["Wasserstein.dirac_spec"], kind: "proof" },
    "rem:meas-measurable-ops": {
      lean: ["Wasserstein.continuous_measurable", "Wasserstein.measurable_ops", "Wasserstein.measurable_seq", "Wasserstein.IsSimpleTex", "Wasserstein.simple_approx"],
      kind: "known",
    },
    "def:meas-pi-lambda-system": {
      lean: ["Wasserstein.IsPiSystemTex", "Wasserstein.IsLambdaSystem"], kind: "def",
    },
    "thm:meas-pi-lambda": { lean: ["Wasserstein.pi_lambda"], kind: "known" },
    "thm:meas-uniqueness": { lean: ["Wasserstein.measure_eq_of_piSystem"], kind: "proof" },
    "def:meas-indicator": {
      lean: ["Wasserstein.indicatorOne", "Wasserstein.integral_indicatorOne"], kind: "def",
    },
    "def:meas-ae": { lean: ["Wasserstein.AETex"], kind: "def" },
    "def:meas-pointwise-convergence": { lean: ["Wasserstein.PointwiseTex", "Wasserstein.MonoDecTex", "Wasserstein.MonoIncTex"], kind: "def" },
    "thm:meas-mct": { lean: ["Wasserstein.mct"], kind: "known" },
    "thm:meas-bounded-convergence": { lean: ["Wasserstein.bounded_convergence"], kind: "proof" },
    "def:meas-cb": { lean: ["Wasserstein.Cb"], kind: "def" },
    "def:meas-weak-convergence": {
      lean: ["Wasserstein.WeakConvOn", "Wasserstein.WeakConvOn_iff", "Wasserstein.WeakConv"], kind: "def",
      note: "列の弱収束のみ形式化する。弱位相は本文の証明で使わない",
    },
    "thm:meas-cb-determines": { lean: ["Wasserstein.eq_of_integral_Cb"], kind: "proof" },
    "def:meas-tight": { lean: ["Wasserstein.IsTight"], kind: "def" },
    "thm:meas-prokhorov": { lean: ["Wasserstein.prokhorov"], kind: "known" },
    "lem:meas-single-tight": { lean: ["Wasserstein.single_tight"], kind: "proof" },
    "thm:meas-holder": { lean: ["Wasserstein.holder"], kind: "known" },
    "thm:meas-minkowski": { lean: ["Wasserstein.minkowski"], kind: "known" },
    "def:rn-hilbert-space": {
      lean: ["Wasserstein.IsInnerProductTex", "Wasserstein.inner_spec", "Wasserstein.IsBoundedFunctional", "Wasserstein.bounded_continuous"],
      kind: "def",
    },
    "rem:rn-l2-notation": { lean: ["Wasserstein.l2_spec"], kind: "def" },
    "lem:rn-l2-complete": { lean: ["Wasserstein.l2_complete"], kind: "proof" },
    "def:meas-pushforward": { lean: ["Wasserstein.pushforward_spec"], kind: "def" },
    "lem:meas-change-of-variables": { lean: ["Wasserstein.change_of_variables"], kind: "proof" },
    "rem:meas-borel-product": {
      lean: ["Wasserstein.borel_product"], kind: "proof",
      note: "k 因子の場合は2因子の繰り返しとして使う",
    },
    "lem:meas-marginal-integral": {
      lean: ["Wasserstein.marginal_integral_fst", "Wasserstein.marginal_integral_snd"], kind: "proof",
    },
    "thm:meas-product": { lean: ["Wasserstein.product_tonelli"], kind: "known" },
    "rem:rn-null-characterization": { lean: ["Wasserstein.absCont_iff_eps_delta"], kind: "proof" },
    "rem:meas-compact-continuous": { lean: ["Wasserstein.compact_continuous_spec"], kind: "known" },
    "thm:meas-ck-separable": { lean: ["Wasserstein.ck_separable"], kind: "proof" },
    "lem:meas-countable-generator": { lean: ["Wasserstein.countable_generator"], kind: "proof" },
    "rem:meas-subspace-borel": {
      lean: ["Wasserstein.subspace_borel", "Wasserstein.subspace_extend"], kind: "proof",
    },
    "lem:meas-compact-regular": { lean: ["Wasserstein.compact_regular"], kind: "proof" },
    "thm:meas-kernel-composition": { lean: ["Wasserstein.kernel_composition"], kind: "proof" },
  },
};
