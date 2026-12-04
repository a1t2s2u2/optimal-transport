import Wasserstein.Ch3.RadonNikodym

/-!
# 第3章 §Riesz–Markov–Kakutani の表現定理（tex: `main/02_disintegration.tex`）
-/

open MeasureTheory Set Filter Topology
open scoped ENNReal NNReal

namespace Wasserstein

/-- **[tex: thm:meas-riesz-representation]** Riesz–Markov–Kakutani の表現定理（正の汎関数の場合；北別府 Thm 5.2.5）。 -/
theorem riesz_markov_kakutani {K : Type*} [MetricSpace K] [CompactSpace K] [Nonempty K]
    [MeasurableSpace K] [BorelSpace K]
    (L : C(K, ℝ) →ₗ[ℝ] ℝ) (hpos : ∀ f : C(K, ℝ), (∀ x, 0 ≤ f x) → 0 ≤ L f) (h1 : L 1 = 1) :
    ∃! μ : Measure K, IsProbabilityMeasure μ ∧ ∀ f : C(K, ℝ), L f = ∫ x, f x ∂μ := by
  sorry

end Wasserstein
