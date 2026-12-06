import Wasserstein.Foundations.Basic

/-!
# 付録：距離空間（tex: `foundations/00_preliminaries.tex` §距離空間）
-/

open MeasureTheory Set Filter Topology
open scoped ENNReal NNReal

namespace Wasserstein

variable {X : Type*} [MetricSpace X]

-- `d(x,A)` は `0` 以上の値の下限なので下に有界
private lemma distToSet_bdd (x : X) (A : Set X) : BddBelow (range fun a : A => dist x a) :=
  ⟨0, by rintro _ ⟨a, rfl⟩; exact dist_nonneg⟩

-- `a ∈ A` ならば `d(x,A) ≤ d(x,a)`
private lemma distToSet_le {x : X} {A : Set X} {a : X} (ha : a ∈ A) : distToSet x A ≤ dist x a :=
  ciInf_le (distToSet_bdd x A) (⟨a, ha⟩ : A)

-- `d(x,A) ≥ 0`
private lemma distToSet_nonneg {x : X} {A : Set X} (hA : A.Nonempty) : 0 ≤ distToSet x A := by
  have : Nonempty A := hA.to_subtype
  exact le_ciInf fun a => dist_nonneg

/-- **[tex: lem:meas-distance-to-set]** 集合への距離。
1. `|d(x,A) - d(y,A)| ≤ d(x,y)`，特に `x ↦ d(x,A)` は連続。
2. `A` が閉集合ならば `d(x,A) = 0 ↔ x ∈ A`。 -/
theorem distToSet_spec {A : Set X} (hA : A.Nonempty) :
    (∀ x y : X, |distToSet x A - distToSet y A| ≤ dist x y) ∧
    Continuous (fun x => distToSet x A) ∧
    (IsClosed A → ∀ x, distToSet x A = 0 ↔ x ∈ A) := by
  have : Nonempty A := hA.to_subtype
  -- tex 1: 任意の a ∈ A で d(x,A) ≤ d(x,a) ≤ d(x,y) + d(y,a)
  have tri : ∀ x y : X, ∀ a ∈ A, distToSet x A ≤ dist x a ∧ dist x a ≤ dist x y + dist y a :=
    fun x y a ha => ⟨distToSet_le ha, dist_triangle x y a⟩
  -- tex: a について下限を取る
  have key : ∀ x y : X, distToSet x A ≤ dist x y + distToSet y A := by
    intro x y
    have : distToSet x A - dist x y ≤ distToSet y A := by
      refine le_ciInf fun a => ?_
      have := tri x y a a.2
      linarith [this.1, this.2]
    linarith
  -- tex: x, y を入れ替えれば主張の不等式
  have h1 : ∀ x y : X, |distToSet x A - distToSet y A| ≤ dist x y := by
    intro x y
    rw [abs_sub_le_iff]
    constructor
    · linarith [key x y]
    · linarith [key y x, dist_comm x y]
  -- tex: 連続性はこれから従う
  have hcont : Continuous (fun x => distToSet x A) :=
    (LipschitzWith.of_le_add fun x y => by linarith [key x y]).continuous
  refine ⟨h1, hcont, ?_⟩
  -- tex 2
  intro hAc x
  constructor
  · intro h0
    by_contra hx
    -- tex: x ∉ A なら補集合は開集合なので B_r(x) ∩ A = ∅ となる r > 0 がある
    have ball_disj : ∃ r > 0, ballTex x r ∩ A = ∅ := by
      obtain ⟨r, hr, hball⟩ := Metric.isOpen_iff.1 hAc.isOpen_compl x hx
      refine ⟨r, hr, eq_empty_iff_forall_notMem.2 fun y hy => hball ?_ hy.2⟩
      simpa [ballTex, Metric.mem_ball, dist_comm] using hy.1
    obtain ⟨r, hr, hball⟩ := ball_disj
    -- tex: d(x,A) ≥ r > 0
    have pos : 0 < r ∧ r ≤ distToSet x A := by
      refine ⟨hr, le_ciInf fun a => ?_⟩
      by_contra hlt
      rw [not_le] at hlt
      have : (a : X) ∈ ballTex x r ∩ A := ⟨by simpa [ballTex] using hlt, a.2⟩
      rw [hball] at this
      exact this
    linarith [pos.1, pos.2]
  · -- tex: x ∈ A なら d(x,A) ≤ d(x,x) = 0
    intro hx
    have zero : distToSet x A ≤ dist x x ∧ dist x x = 0 := ⟨distToSet_le hx, dist_self x⟩
    exact le_antisymm (zero.2 ▸ zero.1) (distToSet_nonneg hA)

/-- **[tex: lem:meas-closed-approx]** 閉集合の指示関数の連続関数による近似
`φ_k(x) := max{1 - k d(x,F), 0}`。 -/
theorem closed_approx {F : Set X} (hFne : F.Nonempty) (hF : IsClosed F) :
    (∀ k : ℕ, Continuous (fun x => max (1 - k * distToSet x F) 0)) ∧
    (∀ k : ℕ, ∀ x, 0 ≤ max (1 - k * distToSet x F) 0 ∧ max (1 - k * distToSet x F) 0 ≤ 1) ∧
    (∀ x, Antitone (fun k : ℕ => max (1 - k * distToSet x F) 0)) ∧
    (∀ x, Tendsto (fun k : ℕ => max (1 - k * distToSet x F) 0) atTop
      (𝓝 (indicatorOne F x))) := by
  obtain ⟨_, hcont, hzero⟩ := distToSet_spec hFne
  -- tex: 連続性は補題 lem:meas-distance-to-set の 2 から従う
  have continuity : ∀ k : ℕ, Continuous (fun x => max (1 - k * distToSet x F) 0) := fun k =>
    (continuous_const.sub (continuous_const.mul hcont)).max continuous_const
  have bounds : ∀ k : ℕ, ∀ x, 0 ≤ max (1 - k * distToSet x F) 0 ∧ max (1 - k * distToSet x F) 0 ≤ 1 := by
    intro k x
    have := distToSet_nonneg (x := x) hFne
    refine ⟨le_max_right _ _, max_le ?_ zero_le_one⟩
    have : 0 ≤ (k : ℝ) * distToSet x F := mul_nonneg k.cast_nonneg this
    linarith
  -- tex: k について単調減少であることは定義から明らか
  have decreasing : ∀ x, Antitone (fun k : ℕ => max (1 - k * distToSet x F) 0) := by
    intro x k l hkl
    have hd := distToSet_nonneg (x := x) hFne
    have : (k : ℝ) * distToSet x F ≤ l * distToSet x F :=
      mul_le_mul_of_nonneg_right (by exact_mod_cast hkl) hd
    exact max_le_max (by linarith) le_rfl
  -- tex: x ∈ F なら φ_k(x) = 1
  have on_F : ∀ x ∈ F, ∀ k : ℕ, max (1 - k * distToSet x F) 0 = 1 := by
    intro x hx k
    have h0 : distToSet x F = 0 := (hzero hF x).2 hx
    simp [h0]
  -- tex: x ∉ F なら 3 より d(x,F) > 0
  have off_F : ∀ x, x ∉ F → 0 < distToSet x F := fun x hx =>
    lt_of_le_of_ne (distToSet_nonneg hFne) (fun h => hx ((hzero hF x).1 h.symm))
  have limit : ∀ x, Tendsto (fun k : ℕ => max (1 - k * distToSet x F) 0) atTop
      (𝓝 (indicatorOne F x)) := by
    intro x
    by_cases hx : x ∈ F
    · rw [indicatorOne, Set.indicator_of_mem hx]
      simp only [on_F x hx]
      exact tendsto_const_nhds
    · -- k が十分大きければ φ_k(x) = 0
      have hpos := off_F x hx
      rw [indicatorOne, Set.indicator_of_notMem hx]
      obtain ⟨N, hN⟩ := exists_nat_ge (1 / distToSet x F)
      refine tendsto_const_nhds.congr' ?_
      filter_upwards [eventually_ge_atTop N] with k hk
      have : (1 : ℝ) ≤ k * distToSet x F := by
        have h1 : 1 / distToSet x F ≤ k := hN.trans (by exact_mod_cast hk)
        rw [div_le_iff₀ hpos] at h1
        linarith
      exact (max_eq_right (by linarith)).symm
  exact ⟨continuity, bounds, decreasing, limit⟩

end Wasserstein
