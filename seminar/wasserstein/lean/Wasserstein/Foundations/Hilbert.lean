import Wasserstein.Foundations.Inequalities

/-!
# 付録：Radon–Nikodym の証明に用いる Hilbert 空間（tex: §Radon--Nikodym の証明に用いる Hilbert 空間）

**[tex: def:rn-hilbert-space]** 実 Hilbert 空間は Mathlib の
`[NormedAddCommGroup H] [InnerProductSpace ℝ H] [CompleteSpace H]` で表す
（ノルムは `‖u‖ = (u,u)^{1/2}`，距離は `‖u - v‖`）。
有界線形汎関数は，線形写像 `L : H →ₗ[ℝ] ℝ` と定数 `C ≥ 0` で `|L u| ≤ C‖u‖` となるものとして書く。

**[tex: rem:rn-l2-notation]** `L²(π)` は Mathlib の `Lp ℝ 2 π`（`π`-a.e. で等しい関数を同一視した空間）で表す。
-/

open MeasureTheory Set Filter Topology
open scoped ENNReal NNReal InnerProductSpace

namespace Wasserstein

/-- **[tex: def:rn-hilbert-space]** 有界線形汎関数。 -/
def IsBoundedFunctional {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    (L : H →ₗ[ℝ] ℝ) : Prop :=
  ∃ C : ℝ, 0 ≤ C ∧ ∀ u, |L u| ≤ C * ‖u‖

/-- **[tex: lem:rn-l2-complete]** `L²` の完備性（Riesz–Fischer）：有限測度 `π` について `L²(π)` は完備。 -/
theorem l2_complete {X : Type*} [MeasurableSpace X] (π : Measure X) [IsFiniteMeasure π] :
    CompleteSpace (Lp ℝ 2 π) := by
  sorry

/-- **[tex: thm:rn-hilbert-riesz]** Riesz–Fréchet の表現定理（実 Hilbert 空間）。 -/
theorem hilbert_riesz {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    [CompleteSpace H] (L : H →ₗ[ℝ] ℝ) (hL : IsBoundedFunctional L) :
    ∃! h : H, ∀ g : H, L g = ⟪h, g⟫_ℝ := by
  sorry

end Wasserstein
