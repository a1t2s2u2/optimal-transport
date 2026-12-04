import Wasserstein.Ch2.Definition

/-!
# 第2章 §最適 coupling の存在（tex: `main/01_wasserstein_metrics.tex`）

**[tex: rem:wp-family-symbol]** は記号の注意のみ（形式化の対象なし）。
-/

open MeasureTheory Set Filter Topology
open scoped ENNReal NNReal

namespace Wasserstein

section

variable {X : Type*} [MetricSpace X] [MeasurableSpace X] [BorelSpace X]
  [TopologicalSpace.SeparableSpace X]

/-- **[tex: lem:wp-cost-lsc]** `p` 次輸送コストの下半連続性（Villani Lem 4.3）。 -/
theorem cost_lsc {p : ℝ} (hp : 1 ≤ p) (π : ℕ → Measure (X × X)) (π' : Measure (X × X))
    (hπ : ∀ k, IsProbabilityMeasure (π k)) [IsProbabilityMeasure π']
    (hconv : WeakConv π π') :
    cost p π' ≤ liminf (fun k => cost p (π k)) atTop := by
  sorry

end

/-- **[tex: lem:wp-plans-tight]** 輸送計画の tightness（Villani Lem 4.4）。 -/
theorem plans_tight {X Y : Type*}
    [MetricSpace X] [MeasurableSpace X] [BorelSpace X] [CompleteSpace X] [TopologicalSpace.SeparableSpace X]
    [MetricSpace Y] [MeasurableSpace Y] [BorelSpace Y] [CompleteSpace Y] [TopologicalSpace.SeparableSpace Y]
    (A : Set (Measure X)) (B : Set (Measure Y)) (hA : A ⊆ Prob X) (hB : B ⊆ Prob Y)
    (hAt : IsTight A) (hBt : IsTight B) :
    IsTight (⋃ μ ∈ A, ⋃ ν ∈ B, Couplings μ ν) := by
  sorry

/-- **[tex: thm:wp-optimal-coupling-existence]** `W_p` の最適 coupling の存在（Villani Thm 4.1）。 -/
theorem optimal_coupling_exists {X : Type*}
    [MetricSpace X] [MeasurableSpace X] [BorelSpace X] [CompleteSpace X] [TopologicalSpace.SeparableSpace X]
    {p : ℝ} (hp : 1 ≤ p) (x₀ : X) {μ ν : Measure X} (hμ : μ ∈ Pp p x₀) (hν : ν ∈ Pp p x₀) :
    ∃ π ∈ Couplings μ ν, Wp p μ ν = cost p π ^ (1 / p) := by
  sorry

end Wasserstein
