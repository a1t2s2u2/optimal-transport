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
  -- 積分の有限性は Mathlib の不等式では不要
  have _ := hfi; have _ := hgi
  have hpq : r.HolderConjugate r' :=
    Real.holderConjugate_iff.2 ⟨hr, by simpa [one_div] using hrr'⟩
  have hFm : AEMeasurable (fun x => ENNReal.ofReal |f x|) μ :=
    (ENNReal.measurable_ofReal.comp (continuous_abs.measurable.comp hf)).aemeasurable
  have hGm : AEMeasurable (fun x => ENNReal.ofReal |g x|) μ :=
    (ENNReal.measurable_ofReal.comp (continuous_abs.measurable.comp hg)).aemeasurable
  have key := ENNReal.lintegral_mul_le_Lp_mul_Lq μ hpq hFm hGm
  have e1 : ∀ x, ENNReal.ofReal |f x * g x| = ENNReal.ofReal |f x| * ENNReal.ofReal |g x| :=
    fun x => by rw [abs_mul, ENNReal.ofReal_mul (abs_nonneg _)]
  have e2 : ∀ (h : Ω → ℝ) (q : ℝ), 0 ≤ q → ∀ x,
      ENNReal.ofReal (|h x| ^ q) = ENNReal.ofReal |h x| ^ q :=
    fun h q hq x => (ENNReal.ofReal_rpow_of_nonneg (abs_nonneg _) hq).symm
  simp only [Pi.mul_apply] at key
  simp_rw [e1, e2 f r (by linarith), e2 g r' (by linarith)]
  exact key

/-- **[tex: thm:meas-minkowski]**（既知）Minkowski の不等式。 -/
theorem minkowski (μ : Measure Ω) {f g : Ω → ℝ} (hf : Measurable f) (hg : Measurable g)
    {p : ℝ} (hp : 1 ≤ p)
    (hfi : ∫⁻ x, ENNReal.ofReal (|f x| ^ p) ∂μ < ∞)
    (hgi : ∫⁻ x, ENNReal.ofReal (|g x| ^ p) ∂μ < ∞) :
    (∫⁻ x, ENNReal.ofReal (|f x + g x| ^ p) ∂μ) ^ (1 / p) ≤
      (∫⁻ x, ENNReal.ofReal (|f x| ^ p) ∂μ) ^ (1 / p) +
      (∫⁻ x, ENNReal.ofReal (|g x| ^ p) ∂μ) ^ (1 / p) := by
  -- 積分の有限性は Mathlib の不等式では不要
  have _ := hfi; have _ := hgi
  have hp0 : 0 ≤ p := by linarith
  have hFm : AEMeasurable (fun x => ENNReal.ofReal |f x|) μ :=
    (ENNReal.measurable_ofReal.comp (continuous_abs.measurable.comp hf)).aemeasurable
  have hGm : AEMeasurable (fun x => ENNReal.ofReal |g x|) μ :=
    (ENNReal.measurable_ofReal.comp (continuous_abs.measurable.comp hg)).aemeasurable
  have key := ENNReal.lintegral_Lp_add_le hFm hGm hp
  have e2 : ∀ (h : Ω → ℝ) x, ENNReal.ofReal (|h x| ^ p) = ENNReal.ofReal |h x| ^ p :=
    fun h x => (ENNReal.ofReal_rpow_of_nonneg (abs_nonneg _) hp0).symm
  simp only [Pi.add_apply] at key
  simp_rw [e2 f, e2 g]
  refine le_trans (ENNReal.rpow_le_rpow (lintegral_mono fun x => ?_) (by positivity)) key
  rw [← ENNReal.ofReal_add (abs_nonneg _) (abs_nonneg _),
    ENNReal.ofReal_rpow_of_nonneg (add_nonneg (abs_nonneg _) (abs_nonneg _)) hp0]
  exact ENNReal.ofReal_le_ofReal (Real.rpow_le_rpow (abs_nonneg _) (abs_add_le _ _) hp0)

end Wasserstein
