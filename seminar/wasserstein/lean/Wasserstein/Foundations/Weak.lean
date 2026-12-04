import Wasserstein.Foundations.Measure

/-!
# 付録：確率測度の弱収束と tightness（tex: §確率測度の弱収束と tightness）
-/

open MeasureTheory Set Filter Topology
open scoped ENNReal NNReal

namespace Wasserstein

variable {X : Type*} [MetricSpace X] [MeasurableSpace X] [BorelSpace X]

/-- **[tex: thm:meas-cb-determines]** 有界連続関数による確率測度の判定。 -/
theorem eq_of_integral_Cb (η ρ : Measure X) [IsProbabilityMeasure η] [IsProbabilityMeasure ρ]
    (h : ∀ f ∈ Cb X, ∫ x, f x ∂η = ∫ x, f x ∂ρ) : η = ρ := by
  sorry

variable [CompleteSpace X] [TopologicalSpace.SeparableSpace X]

/-- **[tex: thm:meas-prokhorov]**（既知）Prokhorov の定理。Polish 空間 `𝒳` 上の確率測度の族 `F` について，
1. `F` 内の任意の列は弱収束する部分列をもつ（極限は `𝒫(𝒳)` の元），
2. `F` は tight，
は同値である。 -/
theorem prokhorov (F : Set (Measure X)) (hF : F ⊆ Prob X) :
    (∀ η : ℕ → Measure X, (∀ k, η k ∈ F) →
      ∃ φ : ℕ → ℕ, StrictMono φ ∧ ∃ η' ∈ Prob X, WeakConv (fun j => η (φ j)) η') ↔
    IsTight F := by
  sorry

/-- **[tex: lem:meas-single-tight]** Polish 空間上の一つの確率測度の tightness（補足の直接証明）。 -/
theorem single_tight (μ : Measure X) [IsProbabilityMeasure μ] : IsTight {μ} := by
  sorry

end Wasserstein
