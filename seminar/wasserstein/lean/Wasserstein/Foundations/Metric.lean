import Wasserstein.Defs

/-!
# 付録：距離空間（tex: `foundations/00_preliminaries.tex` §距離空間）
-/

open MeasureTheory Set Filter Topology
open scoped ENNReal NNReal

namespace Wasserstein

variable {X : Type*} [MetricSpace X]

/-- **[tex: lem:meas-distance-to-set]** 集合への距離。
1. `|d(x,A) - d(y,A)| ≤ d(x,y)`，特に `x ↦ d(x,A)` は連続。
2. `A` が閉集合ならば `d(x,A) = 0 ↔ x ∈ A`。 -/
theorem distToSet_spec {A : Set X} (hA : A.Nonempty) :
    (∀ x y : X, |distToSet x A - distToSet y A| ≤ dist x y) ∧
    Continuous (fun x => distToSet x A) ∧
    (IsClosed A → ∀ x, distToSet x A = 0 ↔ x ∈ A) := by
  sorry

/-- **[tex: lem:meas-closed-approx]** 閉集合の指示関数の連続関数による近似
`φ_k(x) := max{1 - k d(x,F), 0}`。 -/
theorem closed_approx {F : Set X} (hFne : F.Nonempty) (hF : IsClosed F) :
    (∀ k : ℕ, Continuous (fun x => max (1 - k * distToSet x F) 0)) ∧
    (∀ k : ℕ, ∀ x, 0 ≤ max (1 - k * distToSet x F) 0 ∧ max (1 - k * distToSet x F) 0 ≤ 1) ∧
    (∀ x, Antitone (fun k : ℕ => max (1 - k * distToSet x F) 0)) ∧
    (∀ x, Tendsto (fun k : ℕ => max (1 - k * distToSet x F) 0) atTop
      (𝓝 (indicatorOne F x))) := by
  sorry

end Wasserstein
