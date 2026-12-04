import Wasserstein.Ch3.Disintegration

/-!
# 第2章 §Wasserstein 距離の距離性（tex: `main/01_wasserstein_metrics.tex`）

接着補題は第3章の測度分解定理を用いるので，Lean ではこのファイルを第3章の後に置く。

**[tex: rem:wp-metric-references]** は文献との対応の注意のみ（形式化の対象なし）。
-/

open MeasureTheory Set Filter Topology
open scoped ENNReal NNReal

namespace Wasserstein

/-- **[tex: lem:wp-gluing]** 接着補題（Villani (2009) pp. 11–12）。 -/
theorem gluing {X Y Z : Type*}
    [MetricSpace X] [MeasurableSpace X] [BorelSpace X] [CompleteSpace X] [TopologicalSpace.SeparableSpace X]
    [MetricSpace Y] [MeasurableSpace Y] [BorelSpace Y] [CompleteSpace Y] [TopologicalSpace.SeparableSpace Y]
    [MetricSpace Z] [MeasurableSpace Z] [BorelSpace Z] [CompleteSpace Z] [TopologicalSpace.SeparableSpace Z]
    (μ : Measure X) (ν : Measure Y) (ξ : Measure Z)
    [IsProbabilityMeasure μ] [IsProbabilityMeasure ν] [IsProbabilityMeasure ξ]
    (π : Measure (X × Y)) (σ : Measure (Y × Z)) (hπ : π ∈ Couplings μ ν) (hσ : σ ∈ Couplings ν ξ) :
    ∃ γ : Measure (X × Y × Z), IsProbabilityMeasure γ ∧
      ∀ A B C, MeasurableSet A → MeasurableSet B → MeasurableSet C →
        γ (A ×ˢ B ×ˢ (univ : Set Z)) = π (A ×ˢ B) ∧
        γ ((univ : Set X) ×ˢ B ×ˢ C) = σ (B ×ˢ C) := by
  sorry

variable {X : Type*} [MetricSpace X] [MeasurableSpace X] [BorelSpace X] [CompleteSpace X]
  [TopologicalSpace.SeparableSpace X]

/-- **[tex: prop:wp-diagonal-coupling]** 対角集合に集中する coupling。 -/
theorem diagonal_coupling (μ : Measure X) [IsProbabilityMeasure μ] :
    ∃ π ∈ Couplings μ μ, π {z : X × X | ∃ x, z = (x, x)} = 1 := by
  sorry

/-- **[tex: prop:wp-metric]** Wasserstein 距離は `𝒫_p(𝒳)` 上の距離である（Villani Def 6.4）。
距離の公理（tex: def:meas-metric-space）の3条件に，値が `[0,∞)` に入ること（非負性と有限性）を加えて述べる。 -/
theorem W_isMetric {p : ℝ} (hp : 1 ≤ p) (x₀ : X) :
    ∀ μ ∈ Pp p x₀, ∀ ν ∈ Pp p x₀, ∀ ξ ∈ Pp p x₀,
      (0 ≤ W p μ ν ∧ Wp p μ ν < ∞) ∧
      (W p μ ν = 0 ↔ μ = ν) ∧
      W p μ ν = W p ν μ ∧
      W p μ ξ ≤ W p μ ν + W p ν ξ := by
  sorry

/-- **[tex: def:wp-wasserstein-space]** `p` 次の Wasserstein 空間 `(𝒫_p(𝒳), W_p)`。 -/
noncomputable def wassersteinSpace {p : ℝ} (hp : 1 ≤ p) (x₀ : X) : MetricSpace (Pp p x₀) :=
  sorry

/-- **[tex: def:wp-wasserstein-space]** `wassersteinSpace` の距離は `W_p` である。 -/
theorem wassersteinSpace_dist {p : ℝ} (hp : 1 ≤ p) (x₀ : X) (μ ν : Pp p x₀) :
    (wassersteinSpace hp x₀).dist μ ν = W p μ.1 ν.1 := by
  sorry

end Wasserstein
