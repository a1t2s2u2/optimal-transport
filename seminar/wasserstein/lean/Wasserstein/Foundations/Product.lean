import Wasserstein.Foundations.Hilbert

/-!
# 付録：像測度・直積（tex: §像測度，§確率測度の直積と積分表示）

**[tex: def:meas-pushforward]** 像測度 `μ ∘ T⁻¹` は Mathlib の `Measure.map T μ` で表す
（`pushforward_spec` で tex の定義式と一致することを確かめる）。
-/

open MeasureTheory Set Filter Topology
open scoped ENNReal NNReal

namespace Wasserstein

section

variable {Ω Ω' : Type*} [MeasurableSpace Ω] [MeasurableSpace Ω']

/-- **[tex: def:meas-pushforward]** 像測度は `(μ ∘ T⁻¹)(B) = μ(T⁻¹(B))` をみたす測度であり，
`μ` が確率測度なら確率測度である。 -/
theorem pushforward_spec {T : Ω → Ω'} (hT : Measurable T) (μ : Measure Ω) :
    (∀ B, MeasurableSet B → Measure.map T μ B = μ (T ⁻¹' B)) ∧
    (IsProbabilityMeasure μ → IsProbabilityMeasure (Measure.map T μ)) := by
  sorry

/-- **[tex: lem:meas-change-of-variables]** 変数変換公式。 -/
theorem change_of_variables {T : Ω → Ω'} (hT : Measurable T) (μ : Measure Ω) :
    (∀ f : Ω' → ℝ≥0∞, Measurable f →
      ∫⁻ y, f y ∂(Measure.map T μ) = ∫⁻ x, f (T x) ∂μ) ∧
    (∀ f : Ω' → ℝ, Measurable f →
      (Integrable f (Measure.map T μ) ↔ Integrable (f ∘ T) μ) ∧
      ∫ y, f y ∂(Measure.map T μ) = ∫ x, f (T x) ∂μ) := by
  sorry

end

section

variable {X Y : Type*} [MetricSpace X] [MeasurableSpace X] [BorelSpace X]
  [MetricSpace Y] [MeasurableSpace Y] [BorelSpace Y]

/-- **[tex: rem:meas-borel-product]** 可分距離空間の直積の Borel σ-代数は矩形集合が生成する σ-代数と一致し，
矩形集合の全体は π-系である。 -/
theorem borel_product [TopologicalSpace.SeparableSpace X] [TopologicalSpace.SeparableSpace Y] :
    borel (X × Y) = MeasurableSpace.generateFrom
      {S | ∃ A B, MeasurableSet A ∧ MeasurableSet B ∧ S = A ×ˢ B} ∧
    (inferInstance : MeasurableSpace (X × Y)) = borel (X × Y) ∧
    IsPiSystemTex {S : Set (X × Y) | ∃ A B, MeasurableSet A ∧ MeasurableSet B ∧ S = A ×ˢ B} := by
  sorry

/-- **[tex: lem:meas-marginal-integral]** 周辺積分公式（第1周辺分布）。 -/
theorem marginal_integral_fst (π : Measure (X × Y)) [IsProbabilityMeasure π]
    (μ : Measure X) [IsProbabilityMeasure μ]
    (hμ : ∀ A, MeasurableSet A → π (A ×ˢ univ) = μ A) :
    (∀ f : X → ℝ≥0∞, Measurable f → ∫⁻ z, f z.1 ∂π = ∫⁻ x, f x ∂μ) ∧
    (∀ f : X → ℝ, Measurable f → Integrable f μ → ∫ z, f z.1 ∂π = ∫ x, f x ∂μ) := by
  sorry

/-- **[tex: lem:meas-marginal-integral]** 周辺積分公式（第2周辺分布）。 -/
theorem marginal_integral_snd (π : Measure (X × Y)) [IsProbabilityMeasure π]
    (ν : Measure Y) [IsProbabilityMeasure ν]
    (hν : ∀ B, MeasurableSet B → π (univ ×ˢ B) = ν B) :
    (∀ f : Y → ℝ≥0∞, Measurable f → ∫⁻ z, f z.2 ∂π = ∫⁻ y, f y ∂ν) ∧
    (∀ f : Y → ℝ, Measurable f → Integrable f ν → ∫ z, f z.2 ∂π = ∫ y, f y ∂ν) := by
  sorry

/-- **[tex: thm:meas-product]**（既知）直積確率測度と Tonelli の定理。 -/
theorem product_tonelli [TopologicalSpace.SeparableSpace X] [TopologicalSpace.SeparableSpace Y]
    (μ : Measure X) [IsProbabilityMeasure μ] (ν : Measure Y) [IsProbabilityMeasure ν] :
    (∃! ρ : Measure (X × Y), IsProbabilityMeasure ρ ∧
      ∀ A B, MeasurableSet A → MeasurableSet B → ρ (A ×ˢ B) = μ A * ν B) ∧
    IsProbabilityMeasure (μ.prod ν) ∧
    (∀ A B, MeasurableSet A → MeasurableSet B → μ.prod ν (A ×ˢ B) = μ A * ν B) ∧
    (∀ f : X × Y → ℝ≥0∞, Measurable f →
      Measurable (fun x => ∫⁻ y, f (x, y) ∂ν) ∧ Measurable (fun y => ∫⁻ x, f (x, y) ∂μ) ∧
      ∫⁻ z, f z ∂(μ.prod ν) = ∫⁻ x, ∫⁻ y, f (x, y) ∂ν ∂μ ∧
      ∫⁻ z, f z ∂(μ.prod ν) = ∫⁻ y, ∫⁻ x, f (x, y) ∂μ ∂ν) := by
  sorry

end

end Wasserstein
