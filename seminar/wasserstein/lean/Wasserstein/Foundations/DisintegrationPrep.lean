import Wasserstein.Foundations.Product

/-!
# 付録：測度分解のための準備（tex: §測度分解のための準備）

**[tex: rem:meas-compact-continuous]** `C(K)` は Mathlib の `C(K, ℝ)`，`‖f‖_∞` はその上限ノルム `‖f‖` で表す
（`compact_continuous_spec` で一致を確かめる）。
-/

open MeasureTheory Set Filter Topology
open scoped ENNReal NNReal

namespace Wasserstein

/-- **[tex: rem:rn-null-characterization]** 絶対連続性の二つの定義（零集合による定義と ε-δ による定義）の同値性。 -/
theorem absCont_iff_eps_delta {X : Type*} [MeasurableSpace X] (μ ν : Measure X)
    [IsFiniteMeasure μ] [IsFiniteMeasure ν] :
    AbsCont ν μ ↔
      ∀ ε : ℝ, 0 < ε → ∃ δ : ℝ, 0 < δ ∧ ∀ A, MeasurableSet A →
        μ A < ENNReal.ofReal δ → ν A < ENNReal.ofReal ε := by
  sorry

section Compact

variable {K : Type*} [MetricSpace K] [CompactSpace K] [Nonempty K]

/-- **[tex: rem:meas-compact-continuous]** `‖f‖_∞ = sup_{x∈K} |f(x)|` は有限で，
`f⁺ := max{f,0}`，`f⁻ := max{-f,0}` は連続，非負で `f = f⁺ - f⁻`。 -/
theorem compact_continuous_spec (f : C(K, ℝ)) :
    ‖f‖ = ⨆ x, |f x| ∧ BddAbove (range fun x => |f x|) ∧
    Continuous (fun x => max (f x) 0) ∧ Continuous (fun x => max (-f x) 0) ∧
    (∀ x, 0 ≤ max (f x) 0 ∧ 0 ≤ max (-f x) 0 ∧ f x = max (f x) 0 - max (-f x) 0) := by
  sorry

/-- **[tex: thm:meas-ck-separable]** `C(K)` の可分性。さらに定数関数 `1` を含み，有理係数の線形結合について閉じた
可算稠密集合が存在する。 -/
theorem ck_separable :
    TopologicalSpace.SeparableSpace C(K, ℝ) ∧
    ∃ 𝒞 : Set C(K, ℝ), 𝒞.Countable ∧ Dense 𝒞 ∧ (1 : C(K, ℝ)) ∈ 𝒞 ∧
      ∀ f ∈ 𝒞, ∀ g ∈ 𝒞, ∀ a b : ℚ, (a : ℝ) • f + (b : ℝ) • g ∈ 𝒞 := by
  sorry

/-- **[tex: lem:meas-compact-regular]** compact 距離空間上の有限 Borel 測度の正則性。 -/
theorem compact_regular [MeasurableSpace K] [BorelSpace K] (μ : Measure K) [IsFiniteMeasure μ]
    (A : Set K) (hA : MeasurableSet A) (ε : ℝ) (hε : 0 < ε) :
    ∃ F U : Set K, IsClosed F ∧ IsOpen U ∧ F ⊆ A ∧ A ⊆ U ∧ μ (U \ F) < ENNReal.ofReal ε := by
  sorry

end Compact

section

variable {X : Type*} [MetricSpace X] [MeasurableSpace X] [BorelSpace X]

/-- **[tex: lem:meas-countable-generator]** 可分距離空間には Borel σ-代数を生成する可算な π-系が存在する。 -/
theorem countable_generator [TopologicalSpace.SeparableSpace X] :
    ∃ E : Set (Set X), E.Countable ∧ IsPiSystemTex E ∧
      (inferInstance : MeasurableSpace X) = MeasurableSpace.generateFrom E := by
  sorry

/-- **[tex: rem:meas-subspace-borel]** 閉部分空間 `K` の Borel 集合は，`𝒳` の Borel 集合で `K` に含まれるものと一致する。
（`K` 上の Borel σ-代数は部分距離空間としての Borel σ-代数で，Mathlib では部分型の可測空間構造である。） -/
theorem subspace_borel {K : Set X} (hK : IsClosed K) :
    (∀ S : Set K, MeasurableSet S ↔ MeasurableSet (Subtype.val '' S : Set X)) ∧
    (∀ A : Set X, A ⊆ K → (MeasurableSet A ↔ MeasurableSet (Subtype.val ⁻¹' A : Set K))) := by
  sorry

/-- **[tex: rem:meas-subspace-borel]** 閉部分空間上の Borel 測度は `A ↦ ρ(A ∩ K)` により `𝒳` 上の Borel 測度に延長できる。 -/
theorem subspace_extend {K : Set X} (hK : IsClosed K) (ρ : Measure K) :
    ∀ A : Set X, MeasurableSet A →
      Measure.map Subtype.val ρ A = ρ (Subtype.val ⁻¹' (A ∩ K)) := by
  sorry

end

/-- **[tex: thm:meas-kernel-composition]** 確率測度の族を平均した確率測度。 -/
theorem kernel_composition {X Y Z : Type*}
    [MetricSpace X] [MeasurableSpace X] [BorelSpace X] [CompleteSpace X] [TopologicalSpace.SeparableSpace X]
    [MetricSpace Y] [MeasurableSpace Y] [BorelSpace Y] [CompleteSpace Y] [TopologicalSpace.SeparableSpace Y]
    [MetricSpace Z] [MeasurableSpace Z] [BorelSpace Z] [CompleteSpace Z] [TopologicalSpace.SeparableSpace Z]
    (ν : Measure Y) [IsProbabilityMeasure ν]
    (lam : Y → Measure X) (sig : Y → Measure Z)
    (hlam : ∀ y, IsProbabilityMeasure (lam y)) (hsig : ∀ y, IsProbabilityMeasure (sig y))
    (hlamm : ∀ A, MeasurableSet A → Measurable (fun y => lam y A))
    (hsigm : ∀ C, MeasurableSet C → Measurable (fun y => sig y C)) :
    ∃! γ : Measure (X × Y × Z), IsProbabilityMeasure γ ∧
      ∀ A B C, MeasurableSet A → MeasurableSet B → MeasurableSet C →
        γ (A ×ˢ B ×ˢ C) = ∫⁻ y in B, lam y A * sig y C ∂ν := by
  sorry

end Wasserstein
