import Wasserstein.Foundations.DisintegrationPrep

/-!
# 第2章 §設定と定義（tex: `main/01_wasserstein_metrics.tex`）
-/

open MeasureTheory Set Filter Topology
open scoped ENNReal NNReal

namespace Wasserstein

variable {X : Type*} [MetricSpace X] [MeasurableSpace X] [BorelSpace X]

/-- **[tex: lem:wp-p-indep]** `𝒫_p(𝒳)` は基点 `x₀` の選び方によらない。 -/
theorem moment_finite_iff {p : ℝ} (hp : 1 ≤ p) (x₀ x₀' : X) (μ : Measure X)
    [IsProbabilityMeasure μ] :
    moment p x₀ μ < ∞ ↔ moment p x₀' μ < ∞ := by
  sorry

/-- **[tex: rem:wp-welldef]** 距離関数 `d : 𝒳 × 𝒳 → [0,∞)` は
`|d(x,y) - d(x',y')| ≤ d(x,x') + d(y,y')` をみたし，連続，したがって Borel 可測である。 -/
theorem dist_spec [TopologicalSpace.SeparableSpace X] :
    (∀ x y x' y' : X, |dist x y - dist x' y'| ≤ dist x x' + dist y y') ∧
    Continuous (fun z : X × X => dist z.1 z.2) ∧
    Measurable (fun z : X × X => dist z.1 z.2) := by
  sorry

/-- **[tex: lem:wp-finite]** `W_p` の有限性。 -/
theorem Wp_lt_top [TopologicalSpace.SeparableSpace X] {p : ℝ} (hp : 1 ≤ p) (x₀ : X)
    {μ ν : Measure X} (hμ : μ ∈ Pp p x₀) (hν : ν ∈ Pp p x₀) :
    Wp p μ ν < ∞ := by
  sorry

end Wasserstein
