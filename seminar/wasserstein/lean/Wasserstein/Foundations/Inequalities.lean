import Wasserstein.Foundations.Weak

/-!
# 付録：積分不等式（tex: §積分不等式）

Hölder と Minkowski は tex で証明なしに認める標準定理であり，Mathlib の証明から導く。
-/

open MeasureTheory Set Filter Topology
open scoped ENNReal NNReal

namespace Wasserstein

variable {Ω : Type*} [MeasurableSpace Ω]

/-- **[tex: thm:meas-holder]**（既知）Hölder の不等式。 -/
theorem holder (μ : Measure Ω) {f g : Ω → ℝ} (hf : Measurable f) (hg : Measurable g)
    {r r' : ℝ} (hr : 1 < r) (hr' : 1 < r') (hrr' : 1 / r + 1 / r' = 1)
    (hfi : ∫⁻ x, ENNReal.ofReal (|f x| ^ r) ∂μ < ∞)
    (hgi : ∫⁻ x, ENNReal.ofReal (|g x| ^ r') ∂μ < ∞) :
    ∫⁻ x, ENNReal.ofReal |f x * g x| ∂μ ≤
      (∫⁻ x, ENNReal.ofReal (|f x| ^ r) ∂μ) ^ (1 / r) *
      (∫⁻ x, ENNReal.ofReal (|g x| ^ r') ∂μ) ^ (1 / r') := by
  sorry

/-- **[tex: thm:meas-minkowski]**（既知）Minkowski の不等式。 -/
theorem minkowski (μ : Measure Ω) {f g : Ω → ℝ} (hf : Measurable f) (hg : Measurable g)
    {p : ℝ} (hp : 1 ≤ p)
    (hfi : ∫⁻ x, ENNReal.ofReal (|f x| ^ p) ∂μ < ∞)
    (hgi : ∫⁻ x, ENNReal.ofReal (|g x| ^ p) ∂μ < ∞) :
    (∫⁻ x, ENNReal.ofReal (|f x + g x| ^ p) ∂μ) ^ (1 / p) ≤
      (∫⁻ x, ENNReal.ofReal (|f x| ^ p) ∂μ) ^ (1 / p) +
      (∫⁻ x, ENNReal.ofReal (|g x| ^ p) ∂μ) ^ (1 / p) := by
  sorry

end Wasserstein
