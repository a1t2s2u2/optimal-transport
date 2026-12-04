import Wasserstein.Ch3.RMK

/-!
# 第3章 §測度分解定理（tex: `main/02_disintegration.tex`）
-/

open MeasureTheory Set Filter Topology
open scoped ENNReal NNReal

namespace Wasserstein

/-- **[tex: lem:dis-compact]** compact な場合の分解。
（`K × 𝒴` 上の測度は Mathlib の直積 σ-代数上の測度として書く。直積 σ-代数は `Borel(K × 𝒴)` に含まれるので，
`K × 𝒴` 上の Borel 測度を制限すればこの補題が適用でき，tex の主張が従う。） -/
theorem disintegration_compact {K Y : Type*} [MetricSpace K] [CompactSpace K] [Nonempty K]
    [MeasurableSpace K] [BorelSpace K] [MetricSpace Y] [MeasurableSpace Y] [BorelSpace Y]
    (π : Measure (K × Y)) [IsFiniteMeasure π] (hπ : π ≠ 0) :
    ∃ lam : Y → Measure K, (∀ y, IsProbabilityMeasure (lam y)) ∧
      (∀ A, MeasurableSet A → Measurable (fun y => lam y A)) ∧
      ∀ A B, MeasurableSet A → MeasurableSet B →
        π (A ×ˢ B) = ∫⁻ y in B, lam y A ∂(Measure.map Prod.snd π) := by
  sorry

/-- **[tex: thm:meas-disintegration]** 測度分解定理（接着補題で用いる形）。存在と `ν`-a.e. の一意性。
`ν(B) := π(𝒳 × B)` は `Measure.map Prod.snd π` で表す。 -/
theorem disintegration {X Y : Type*}
    [MetricSpace X] [MeasurableSpace X] [BorelSpace X] [CompleteSpace X] [TopologicalSpace.SeparableSpace X]
    [MetricSpace Y] [MeasurableSpace Y] [BorelSpace Y] [CompleteSpace Y] [TopologicalSpace.SeparableSpace Y]
    (π : Measure (X × Y)) [IsProbabilityMeasure π] :
    (∃ lam : Y → Measure X, (∀ y, IsProbabilityMeasure (lam y)) ∧
      (∀ A, MeasurableSet A → Measurable (fun y => lam y A)) ∧
      ∀ A B, MeasurableSet A → MeasurableSet B →
        π (A ×ˢ B) = ∫⁻ y in B, lam y A ∂(Measure.map Prod.snd π)) ∧
    ∀ lam lam' : Y → Measure X,
      (∀ y, IsProbabilityMeasure (lam y)) →
      (∀ A, MeasurableSet A → Measurable (fun y => lam y A)) →
      (∀ A B, MeasurableSet A → MeasurableSet B →
        π (A ×ˢ B) = ∫⁻ y in B, lam y A ∂(Measure.map Prod.snd π)) →
      (∀ y, IsProbabilityMeasure (lam' y)) →
      (∀ A, MeasurableSet A → Measurable (fun y => lam' y A)) →
      (∀ A B, MeasurableSet A → MeasurableSet B →
        π (A ×ˢ B) = ∫⁻ y in B, lam' y A ∂(Measure.map Prod.snd π)) →
      ∃ N : Set Y, MeasurableSet N ∧ Measure.map Prod.snd π N = 0 ∧ ∀ y ∉ N, lam y = lam' y := by
  sorry

end Wasserstein
