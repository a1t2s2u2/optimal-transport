import Wasserstein.Foundations.DisintegrationPrep

/-!
# 第2章 §設定と定義（tex: `main/01_wasserstein_metrics.tex`）
-/

open MeasureTheory Set Filter Topology
open scoped ENNReal NNReal

namespace Wasserstein

variable {X : Type*} [MetricSpace X] [MeasurableSpace X] [BorelSpace X]

omit [MeasurableSpace X] [BorelSpace X] in
-- 三角不等式と凸性の評価 (a+b)^p ≤ 2^{p-1}(a^p+b^p) を `[0,∞]` で書いたもの
private lemma ofReal_dist_rpow_le {p : ℝ} (hp : 1 ≤ p) (x y z : X) :
    ENNReal.ofReal (dist x z ^ p) ≤
      2 ^ (p - 1) * (ENNReal.ofReal (dist x y ^ p) + ENNReal.ofReal (dist y z ^ p)) := by
  have hp0 : 0 ≤ p := by linarith
  -- 三角不等式 d(x,z) ≤ d(x,y) + d(y,z)
  have h1 : dist x z ^ p ≤ (dist x y + dist y z) ^ p :=
    Real.rpow_le_rpow dist_nonneg (dist_triangle x y z) hp0
  calc ENNReal.ofReal (dist x z ^ p) ≤ ENNReal.ofReal ((dist x y + dist y z) ^ p) :=
        ENNReal.ofReal_le_ofReal h1
    _ = (ENNReal.ofReal (dist x y) + ENNReal.ofReal (dist y z)) ^ p := by
        rw [← ENNReal.ofReal_rpow_of_nonneg (add_nonneg dist_nonneg dist_nonneg) hp0,
          ENNReal.ofReal_add dist_nonneg dist_nonneg]
    -- 凸性の評価
    _ ≤ 2 ^ (p - 1) * (ENNReal.ofReal (dist x y) ^ p + ENNReal.ofReal (dist y z) ^ p) :=
        ENNReal.rpow_add_le_mul_rpow_add_rpow _ _ hp
    _ = 2 ^ (p - 1) * (ENNReal.ofReal (dist x y ^ p) + ENNReal.ofReal (dist y z ^ p)) := by
        rw [ENNReal.ofReal_rpow_of_nonneg dist_nonneg hp0,
          ENNReal.ofReal_rpow_of_nonneg dist_nonneg hp0]

-- 被積分関数 x ↦ d(x,x₀)^p の可測性
private lemma measurable_ofReal_dist_rpow (p : ℝ) (x₀ : X) :
    Measurable (fun x => ENNReal.ofReal (dist x x₀ ^ p)) :=
  ENNReal.measurable_ofReal.comp
    ((continuous_id.dist continuous_const).measurable.pow_const p)

-- 基点の変更：∫ d(x,x₀')^p dμ ≤ 2^{p-1}(∫ d(x,x₀)^p dμ + d(x₀,x₀')^p)
private lemma moment_le {p : ℝ} (hp : 1 ≤ p) (x₀ x₀' : X) (μ : Measure X)
    [IsProbabilityMeasure μ] :
    moment p x₀' μ ≤ 2 ^ (p - 1) * (moment p x₀ μ + ENNReal.ofReal (dist x₀ x₀' ^ p)) := by
  unfold moment
  calc ∫⁻ x, ENNReal.ofReal (dist x x₀' ^ p) ∂μ
      ≤ ∫⁻ x, 2 ^ (p - 1) * (ENNReal.ofReal (dist x x₀ ^ p) +
          ENNReal.ofReal (dist x₀ x₀' ^ p)) ∂μ :=
        lintegral_mono fun x => ofReal_dist_rpow_le hp x x₀ x₀'
    _ = 2 ^ (p - 1) * (∫⁻ x, ENNReal.ofReal (dist x x₀ ^ p) ∂μ +
          ENNReal.ofReal (dist x₀ x₀' ^ p)) := by
        rw [lintegral_const_mul' _ _
            (ENNReal.rpow_ne_top_of_nonneg (by linarith) ENNReal.ofNat_ne_top),
          lintegral_add_right _ measurable_const, lintegral_const, measure_univ, mul_one]

/-- **[tex: lem:wp-p-indep]** `𝒫_p(𝒳)` は基点 `x₀` の選び方によらない。 -/
theorem moment_finite_iff {p : ℝ} (hp : 1 ≤ p) (x₀ x₀' : X) (μ : Measure X)
    [IsProbabilityMeasure μ] :
    moment p x₀ μ < ∞ ↔ moment p x₀' μ < ∞ := by
  -- tex: 三角不等式と凸性から従う評価 (a+b)^p ≤ 2^{p-1}(a^p + b^p)
  have pointwise : ∀ x a b : X, ENNReal.ofReal (dist x b ^ p) ≤
      2 ^ (p - 1) * (ENNReal.ofReal (dist x a ^ p) + ENNReal.ofReal (dist a b ^ p)) :=
    fun x a b => ofReal_dist_rpow_le hp x a b
  -- tex: 積分すると
  have bound : ∀ a b : X, ∫⁻ x, ENNReal.ofReal (dist x b ^ p) ∂μ ≤
      2 ^ (p - 1) * (∫⁻ x, ENNReal.ofReal (dist x a ^ p) ∂μ + ENNReal.ofReal (dist a b ^ p)) :=
    fun a b => moment_le hp a b μ
  have : (2 : ℝ≥0∞) ^ (p - 1) ≠ ∞ :=
    ENNReal.rpow_ne_top_of_nonneg (by linarith) ENNReal.ofNat_ne_top
  -- tex: x₀ を基点とする積分が有限なら x₀' を基点とする積分も有限
  have key : ∀ a b : X, ∫⁻ x, ENNReal.ofReal (dist x a ^ p) ∂μ < ∞ →
      ∫⁻ x, ENNReal.ofReal (dist x b ^ p) ∂μ < ∞ := fun a b ha =>
    lt_of_le_of_lt (bound a b)
      (ENNReal.mul_lt_top this.lt_top (ENNReal.add_lt_top.2 ⟨ha, ENNReal.ofReal_lt_top⟩))
  -- x₀, x₀' を入れ替えれば逆も従う
  exact ⟨key x₀ x₀', key x₀' x₀⟩

/-- **[tex: rem:wp-welldef]** 距離関数 `d : 𝒳 × 𝒳 → [0,∞)` は
`|d(x,y) - d(x',y')| ≤ d(x,x') + d(y,y')` をみたし，連続，したがって Borel 可測である。 -/
theorem dist_spec [TopologicalSpace.SeparableSpace X] :
    (∀ x y x' y' : X, |dist x y - dist x' y'| ≤ dist x x' + dist y y') ∧
    Continuous (fun z : X × X => dist z.1 z.2) ∧
    Measurable (fun z : X × X => dist z.1 z.2) := by
  -- tex: 三角不等式
  have triangle : ∀ x y x' y' : X, dist x y ≤ dist x x' + dist x' y' + dist y' y :=
    fun x y x' y' => (dist_triangle x y' y).trans (by linarith [dist_triangle x x' y'])
  -- tex: x, y と x', y' を入れ替える
  have hlip : ∀ x y x' y' : X, |dist x y - dist x' y'| ≤ dist x x' + dist y y' := by
    intro x y x' y'
    rw [abs_sub_le_iff]
    constructor
    · linarith [triangle x y x' y', dist_comm y' y]
    · linarith [triangle x' y' x y, dist_comm x' x]
  -- tex: 2 は 1 から
  have hcont : Continuous (fun z : X × X => dist z.1 z.2) := continuous_fst.dist continuous_snd
  -- tex: 3 は 2 から（連続関数は Borel 可測）
  have hmeas : Measurable (fun z : X × X => dist z.1 z.2) := hcont.measurable
  exact ⟨hlip, hcont, hmeas⟩

/-- **[tex: lem:wp-finite]** `W_p` の有限性。 -/
theorem Wp_lt_top [TopologicalSpace.SeparableSpace X] {p : ℝ} (hp : 1 ≤ p) (x₀ : X)
    {μ ν : Measure X} (hμ : μ ∈ Pp p x₀) (hν : ν ∈ Pp p x₀) :
    Wp p μ ν < ∞ := by
  obtain ⟨hμp, hμm⟩ := hμ
  obtain ⟨hνp, hνm⟩ := hν
  have _hp0 : 0 < p := by linarith
  -- tex: 三角不等式と凸性の評価
  have pointwise : ∀ x y : X, ENNReal.ofReal (dist x y ^ p) ≤
      2 ^ (p - 1) * (ENNReal.ofReal (dist x x₀ ^ p) + ENNReal.ofReal (dist x₀ y ^ p)) :=
    fun x y => ofReal_dist_rpow_le hp x x₀ y
  -- tex: 直積確率測度 μ ⊗ ν は μ, ν の coupling
  obtain ⟨-, hprob, hrect, -⟩ := product_tonelli μ ν
  have hfst : ∀ A : Set X, MeasurableSet A → μ.prod ν (A ×ˢ univ) = μ A := fun A hA => by
    rw [hrect A univ hA MeasurableSet.univ, measure_univ, mul_one]
  have hsnd : ∀ B : Set X, MeasurableSet B → μ.prod ν (univ ×ˢ B) = ν B := fun B hB => by
    rw [hrect univ B MeasurableSet.univ hB, measure_univ, one_mul]
  have coupling : μ.prod ν ∈ Couplings μ ν := ⟨hprob, hfst, hsnd⟩
  -- tex: 周辺積分公式
  have marginal_μ : ∫⁻ z, ENNReal.ofReal (dist z.1 x₀ ^ p) ∂(μ.prod ν) = ∫⁻ x, ENNReal.ofReal (dist x x₀ ^ p) ∂μ :=
    (marginal_integral_fst (μ.prod ν) μ hfst).1 _ (measurable_ofReal_dist_rpow p x₀)
  have marginal_ν : ∫⁻ z, ENNReal.ofReal (dist x₀ z.2 ^ p) ∂(μ.prod ν) = ∫⁻ y, ENNReal.ofReal (dist x₀ y ^ p) ∂ν := by
    simp_rw [dist_comm x₀]
    exact (marginal_integral_snd (μ.prod ν) ν hsnd).1 _ (measurable_ofReal_dist_rpow p x₀)
  have _h2 : (2 : ℝ≥0∞) ^ (p - 1) ≠ ∞ := ENNReal.rpow_ne_top_of_nonneg (by linarith) ENNReal.ofNat_ne_top
  -- tex: 最後の不等式は μ, ν ∈ 𝒫_p による
  have estimate : ∫⁻ z, ENNReal.ofReal (dist z.1 z.2 ^ p) ∂(μ.prod ν) ≤
        2 ^ (p - 1) * (∫⁻ x, ENNReal.ofReal (dist x x₀ ^ p) ∂μ + ∫⁻ y, ENNReal.ofReal (dist x₀ y ^ p) ∂ν) ∧
      2 ^ (p - 1) * (∫⁻ x, ENNReal.ofReal (dist x x₀ ^ p) ∂μ + ∫⁻ y, ENNReal.ofReal (dist x₀ y ^ p) ∂ν) < ∞ := by
    refine ⟨?_, ENNReal.mul_lt_top _h2.lt_top (ENNReal.add_lt_top.2 ⟨hμm, ?_⟩)⟩
    · calc ∫⁻ z, ENNReal.ofReal (dist z.1 z.2 ^ p) ∂(μ.prod ν)
          ≤ ∫⁻ z, 2 ^ (p - 1) * (ENNReal.ofReal (dist z.1 x₀ ^ p) +
              ENNReal.ofReal (dist x₀ z.2 ^ p)) ∂(μ.prod ν) := lintegral_mono fun z => pointwise z.1 z.2
        _ = 2 ^ (p - 1) * (∫⁻ z, ENNReal.ofReal (dist z.1 x₀ ^ p) ∂(μ.prod ν) +
              ∫⁻ z, ENNReal.ofReal (dist x₀ z.2 ^ p) ∂(μ.prod ν)) := by
            rw [lintegral_const_mul' _ _ _h2,
              lintegral_add_left (f := fun z : X × X => ENNReal.ofReal (dist z.1 x₀ ^ p))
                ((measurable_ofReal_dist_rpow p x₀).comp measurable_fst)]
        _ = _ := by rw [marginal_μ, marginal_ν]
    · simpa [moment, dist_comm x₀] using hνm
  -- tex: 有限のコストをもつ coupling があるので下限も有限
  have inf_le : Wp p μ ν ≤ cost p (μ.prod ν) ^ (1 / p) := iInf₂_le (μ.prod ν) coupling
  exact lt_of_le_of_lt inf_le (ENNReal.rpow_lt_top_of_nonneg (by positivity)
    (lt_of_le_of_lt estimate.1 estimate.2).ne)

end Wasserstein
