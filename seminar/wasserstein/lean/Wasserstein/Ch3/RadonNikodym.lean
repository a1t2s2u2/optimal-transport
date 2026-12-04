import Wasserstein.Ch2.Existence

/-!
# 第3章 §Radon–Nikodym の定理（tex: `main/02_disintegration.tex`）

記号は北別府 p.57 に合わせ，可測空間を `(X, Σ)` とする。
-/

open MeasureTheory Set Filter Topology
open scoped ENNReal NNReal

namespace Wasserstein

variable {X : Type*} [MeasurableSpace X]

/-- **[tex: lem:rn-integral-formula]** 密度による積分公式。 -/
theorem integral_formula (μ π : Measure X) (w : X → ℝ≥0∞) (hw : Measurable w)
    (h : ∀ A, MeasurableSet A → μ A = ∫⁻ x in A, w x ∂π) :
    ∀ u : X → ℝ≥0∞, Measurable u → ∫⁻ x, u x ∂μ = ∫⁻ x, u x * w x ∂π := by
  sorry

/-- **[tex: lem:rn-pointwise-bound]** 積分の比較による各点評価。 -/
theorem pointwise_bound (μ : Measure X) [IsFiniteMeasure μ] (u : X → ℝ) (hu : Measurable u)
    (hui : Integrable u μ) (c : ℝ)
    (h : ∀ A, MeasurableSet A → ∫ x in A, u x ∂μ ≤ c * (μ A).toReal) :
    ∀ᵐ x ∂μ, u x ≤ c := by
  sorry

/-- **[tex: thm:meas-radon-nikodym] 証明の3**：集合上の積分がすべて一致する可積分関数は a.e. で等しい。
（測度分解でも再利用する。） -/
theorem ae_eq_of_setIntegral_eq (μ : Measure X) [IsFiniteMeasure μ] (u v : X → ℝ)
    (hu : Measurable u) (hv : Measurable v) (hui : Integrable u μ) (hvi : Integrable v μ)
    (h : ∀ A, MeasurableSet A → ∫ x in A, u x ∂μ = ∫ x in A, v x ∂μ) :
    u =ᵐ[μ] v := by
  sorry

/-- **[tex: thm:meas-radon-nikodym]** Radon–Nikodym の定理（有限測度の場合；北別府 Cor 4.6.2）。 -/
theorem radon_nikodym (μ ν : Measure X) [IsFiniteMeasure μ] [IsFiniteMeasure ν]
    (hνμ : AbsCont ν μ) :
    ∃ f : X → ℝ, Measurable f ∧ (∀ x, 0 ≤ f x) ∧ Integrable f μ ∧
      (∀ A, MeasurableSet A → ν A = ∫⁻ x in A, ENNReal.ofReal (f x) ∂μ) ∧
      ∀ g : X → ℝ, Measurable g → (∀ x, 0 ≤ g x) → Integrable g μ →
        (∀ A, MeasurableSet A → ν A = ∫⁻ x in A, ENNReal.ofReal (g x) ∂μ) → f =ᵐ[μ] g := by
  sorry

/-- **[tex: cor:rn-density-integral]** 密度による積分の書き換え。 -/
theorem density_integral (μ ν : Measure X) (f : X → ℝ) (hf : Measurable f)
    (hfν : ∀ A, MeasurableSet A → ν A = ∫⁻ x in A, ENNReal.ofReal (f x) ∂μ) :
    ∀ g : X → ℝ≥0∞, Measurable g → ∫⁻ x, g x ∂ν = ∫⁻ x, g x * ENNReal.ofReal (f x) ∂μ := by
  sorry

/-- **[tex: rem:rn-null-characterization]** 絶対連続性の二つの定義（零集合による定義と ε-δ による定義）の同値性。 -/
theorem absCont_iff_eps_delta (μ ν : Measure X)
    [IsFiniteMeasure μ] [IsFiniteMeasure ν] :
    AbsCont ν μ ↔
      ∀ ε : ℝ, 0 < ε → ∃ δ : ℝ, 0 < δ ∧ ∀ A, MeasurableSet A →
        μ A < ENNReal.ofReal δ → ν A < ENNReal.ofReal ε := by
  sorry

end Wasserstein
