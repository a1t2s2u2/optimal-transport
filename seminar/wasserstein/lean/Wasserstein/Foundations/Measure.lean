import Wasserstein.Foundations.Metric

/-!
# 付録：測度と可測関数・収束定理（tex: §測度と可測関数，§指示関数と a.e.，§収束定理）
-/

open MeasureTheory Set Filter Topology
open scoped ENNReal NNReal

namespace Wasserstein

section

variable {Ω : Type*}

/-- **[tex: thm:meas-pi-lambda]**（既知）Dynkin の π-λ 定理。
π-系 `C` が λ-系 `D` に含まれるならば `σ(C) ⊆ D`。 -/
theorem pi_lambda (C D : Set (Set Ω)) (hC : IsPiSystemTex C) (hD : IsLambdaSystem D)
    (hCD : C ⊆ D) :
    ∀ A, MeasurableSet[MeasurableSpace.generateFrom C] A → A ∈ D := by
  sorry

/-- **[tex: thm:meas-uniqueness]** 有限測度の一致定理。 -/
theorem measure_eq_of_piSystem {m : MeasurableSpace Ω} (C : Set (Set Ω))
    (hm : m = MeasurableSpace.generateFrom C) (hC : IsPiSystemTex C)
    (μ ν : Measure Ω) [IsFiniteMeasure μ] [IsFiniteMeasure ν]
    (huniv : μ univ = ν univ) (hCeq : ∀ A ∈ C, μ A = ν A) : μ = ν := by
  sorry

variable [MeasurableSpace Ω]

/-- **[tex: rem:meas-dirac]** Dirac 測度 `δ_x(A) = 1_A(x)` は確率測度である。 -/
theorem dirac_spec (x : Ω) :
    IsProbabilityMeasure (Measure.dirac x) ∧
    ∀ A, MeasurableSet A → Measure.dirac x A = A.indicator 1 x := by
  sorry

/-- **[tex: def:meas-indicator]** `μ` が確率測度で `A` が可測のとき `∫ 1_A dμ = μ(A)`。 -/
theorem integral_indicatorOne (μ : Measure Ω) [IsProbabilityMeasure μ] {A : Set Ω}
    (hA : MeasurableSet A) : ∫ x, indicatorOne A x ∂μ = (μ A).toReal := by
  sorry

/-- **[tex: thm:meas-mct]**（既知）単調収束定理。 -/
theorem mct (μ : Measure Ω) (f : ℕ → Ω → ℝ≥0∞) (F : Ω → ℝ≥0∞) (hf : ∀ n, Measurable (f n))
    (hmono : ∀ x, Monotone (fun n => f n x))
    (hlim : ∀ x, Tendsto (fun n => f n x) atTop (𝓝 (F x))) :
    Tendsto (fun n => ∫⁻ x, f n x ∂μ) atTop (𝓝 (∫⁻ x, F x ∂μ)) := by
  sorry

/-- **[tex: thm:meas-bounded-convergence]** 有界収束定理。 -/
theorem bounded_convergence (μ : Measure Ω) [IsFiniteMeasure μ] (f : ℕ → Ω → ℝ) (F : Ω → ℝ)
    (hf : ∀ n, Measurable (f n)) (hlim : ∀ x, Tendsto (fun n => f n x) atTop (𝓝 (F x)))
    (M : ℝ) (hM : ∀ n x, |f n x| ≤ M) :
    Measurable F ∧ Tendsto (fun n => ∫ x, f n x ∂μ) atTop (𝓝 (∫ x, F x ∂μ)) := by
  sorry

end

end Wasserstein
