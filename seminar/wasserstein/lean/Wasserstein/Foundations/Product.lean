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

/-- 変数変換公式・周辺積分公式の共通部分（非負可測関数）：可測集合 `B` で `ν(B) = μ(T⁻¹(B))` ならば，
指示関数 → 非負単関数 → 単調極限（単調収束定理）の順に `∫ f dν = ∫ f ∘ T dμ`。 -/
private theorem lintegral_comp_of_preimage {T : Ω → Ω'} (hT : Measurable T) {μ : Measure Ω}
    {ν : Measure Ω'} (h : ∀ B, MeasurableSet B → ν B = μ (T ⁻¹' B)) :
    ∀ f : Ω' → ℝ≥0∞, Measurable f → ∫⁻ y, f y ∂ν = ∫⁻ x, f (T x) ∂μ := by
  intro f hf
  refine Measurable.ennreal_induction
    (motive := fun f => ∫⁻ y, f y ∂ν = ∫⁻ x, f (T x) ∂μ) ?_ ?_ ?_ hf
  · -- `f = c 1_B` のとき：`1_B ∘ T = 1_{T⁻¹(B)}` だから両辺は `c ν(B) = c μ(T⁻¹(B))`
    intro c B hB
    have hcomp : (fun x => B.indicator (fun _ => c) (T x)) = (T ⁻¹' B).indicator (fun _ => c) := by
      ext x; by_cases hx : T x ∈ B <;> simp [hx]
    rw [hcomp, lintegral_indicator_const hB, lintegral_indicator_const (hT hB), h B hB]
  · -- 非負単関数のとき：積分の線形性
    intro f g _ hf hg ihf ihg
    simp only [Pi.add_apply]
    rw [lintegral_add_left hf, lintegral_add_left (f := fun x => f (T x)) (hf.comp hT), ihf, ihg]
  · -- 非負可測関数のとき：単調列 `s_n ↑ f` に単調収束定理を両辺で適用
    intro f hf hmono ih
    have h1 := mct ν f (fun y => ⨆ n, f n y) hf (fun y m n hmn => hmono hmn y)
      (fun y => tendsto_atTop_iSup (fun m n hmn => hmono hmn y))
    have h2 := mct μ (fun n x => f n (T x)) (fun x => ⨆ n, f n (T x)) (fun n => (hf n).comp hT)
      (fun x m n hmn => hmono hmn (T x))
      (fun x => tendsto_atTop_iSup (fun m n hmn => hmono hmn (T x)))
    simp only [ih] at h1
    exact tendsto_nhds_unique h1 h2

/-- 変数変換公式・周辺積分公式の共通部分（実数値関数）：`f = f⁺ - f⁻` と分解して非負の場合を適用する。 -/
private theorem integral_comp_of_preimage {T : Ω → Ω'} (hT : Measurable T) {μ : Measure Ω}
    {ν : Measure Ω'} (h : ∀ B, MeasurableSet B → ν B = μ (T ⁻¹' B)) :
    ∀ f : Ω' → ℝ, Measurable f →
      (Integrable f ν ↔ Integrable (f ∘ T) μ) ∧ ∫ y, f y ∂ν = ∫ x, f (T x) ∂μ := by
  intro f hf
  have hl := lintegral_comp_of_preimage hT h
  -- 絶対収束の条件：`|f|` に非負の場合を適用
  have habs := hl (fun y => ‖f y‖ₑ) hf.eNorm
  have hint : Integrable f ν ↔ Integrable (f ∘ T) μ := by
    constructor
    · rintro ⟨-, hfi⟩
      exact ⟨(hf.comp hT).aestronglyMeasurable, by
        rw [hasFiniteIntegral_def] at hfi ⊢; simpa [habs] using hfi⟩
    · rintro ⟨-, hfi⟩
      exact ⟨hf.aestronglyMeasurable, by
        rw [hasFiniteIntegral_def] at hfi ⊢; simpa [habs] using hfi⟩
  refine ⟨hint, ?_⟩
  by_cases hi : Integrable f ν
  · -- `f⁺ = max{f,0}`，`f⁻ = max{-f,0}` のそれぞれに非負の場合を適用して差を取る
    have hi' : Integrable (fun x => f (T x)) μ := hint.1 hi
    rw [integral_eq_lintegral_pos_part_sub_lintegral_neg_part hi,
      integral_eq_lintegral_pos_part_sub_lintegral_neg_part hi',
      hl (fun y => ENNReal.ofReal (f y)) (ENNReal.measurable_ofReal.comp hf),
      hl (fun y => ENNReal.ofReal (-f y)) (ENNReal.measurable_ofReal.comp hf.neg)]
  · have hi' : ¬ Integrable (fun x => f (T x)) μ := fun h' => hi (hint.2 h')
    rw [integral_undef hi, integral_undef hi']

/-- **[tex: def:meas-pushforward]** 像測度は `(μ ∘ T⁻¹)(B) = μ(T⁻¹(B))` をみたす測度であり，
`μ` が確率測度なら確率測度である。 -/
theorem pushforward_spec {T : Ω → Ω'} (hT : Measurable T) (μ : Measure Ω) :
    (∀ B, MeasurableSet B → Measure.map T μ B = μ (T ⁻¹' B)) ∧
    (IsProbabilityMeasure μ → IsProbabilityMeasure (Measure.map T μ)) := by
  refine ⟨fun B hB => Measure.map_apply hT hB, fun hμ => ⟨?_⟩⟩
  rw [Measure.map_apply hT MeasurableSet.univ, preimage_univ, measure_univ]

/-- **[tex: lem:meas-change-of-variables]** 変数変換公式。 -/
theorem change_of_variables {T : Ω → Ω'} (hT : Measurable T) (μ : Measure Ω) :
    (∀ f : Ω' → ℝ≥0∞, Measurable f →
      ∫⁻ y, f y ∂(Measure.map T μ) = ∫⁻ x, f (T x) ∂μ) ∧
    (∀ f : Ω' → ℝ, Measurable f →
      (Integrable f (Measure.map T μ) ↔ Integrable (f ∘ T) μ) ∧
      ∫ y, f y ∂(Measure.map T μ) = ∫ x, f (T x) ∂μ) := by
  -- 像測度の定義式 `(μ ∘ T⁻¹)(B) = μ(T⁻¹(B))`
  have h := (pushforward_spec hT μ).1
  exact ⟨lintegral_comp_of_preimage hT h, integral_comp_of_preimage hT h⟩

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
  refine ⟨?_, ?_, ?_⟩
  · rw [← (Prod.borelSpace (α := X) (β := Y)).measurable_eq, ← generateFrom_prod]
    congr 1
    ext S
    simp only [mem_image2, mem_ofPred_eq]
    constructor
    · rintro ⟨A, hA, B, hB, rfl⟩; exact ⟨A, B, hA, hB, rfl⟩
    · rintro ⟨A, B, hA, hB, rfl⟩; exact ⟨A, hA, B, hB, rfl⟩
  · exact (Prod.borelSpace (α := X) (β := Y)).measurable_eq
  · refine ⟨⟨univ ×ˢ univ, univ, univ, MeasurableSet.univ, MeasurableSet.univ, rfl⟩, ?_⟩
    rintro _ ⟨A, B, hA, hB, rfl⟩ _ ⟨A', B', hA', hB', rfl⟩
    exact ⟨A ∩ A', B ∩ B', hA.inter hA', hB.inter hB', prod_inter_prod⟩

/-- **[tex: lem:meas-marginal-integral]** 周辺積分公式（第1周辺分布）。 -/
theorem marginal_integral_fst (π : Measure (X × Y)) [IsProbabilityMeasure π]
    (μ : Measure X) [IsProbabilityMeasure μ]
    (hμ : ∀ A, MeasurableSet A → π (A ×ˢ univ) = μ A) :
    (∀ f : X → ℝ≥0∞, Measurable f → ∫⁻ z, f z.1 ∂π = ∫⁻ x, f x ∂μ) ∧
    (∀ f : X → ℝ, Measurable f → Integrable f μ → ∫ z, f z.1 ∂π = ∫ x, f x ∂μ) := by
  -- 指示関数の場合：`π(A × 𝒴) = μ(A)`。座標写像 `(x,y) ↦ x` は可測
  have h : ∀ A, MeasurableSet A → μ A = π (Prod.fst ⁻¹' A) := fun A hA => by
    rw [← prod_univ, hμ A hA]
  -- 指示関数 → 非負単関数 → 非負可測関数（単調収束定理）
  refine ⟨fun f hf => (lintegral_comp_of_preimage measurable_fst h f hf).symm, ?_⟩
  -- 可積分な場合：`f = f⁺ - f⁻`
  intro f hf _
  exact ((integral_comp_of_preimage measurable_fst h f hf).2).symm

/-- **[tex: lem:meas-marginal-integral]** 周辺積分公式（第2周辺分布）。 -/
theorem marginal_integral_snd (π : Measure (X × Y)) [IsProbabilityMeasure π]
    (ν : Measure Y) [IsProbabilityMeasure ν]
    (hν : ∀ B, MeasurableSet B → π (univ ×ˢ B) = ν B) :
    (∀ f : Y → ℝ≥0∞, Measurable f → ∫⁻ z, f z.2 ∂π = ∫⁻ y, f y ∂ν) ∧
    (∀ f : Y → ℝ, Measurable f → Integrable f ν → ∫ z, f z.2 ∂π = ∫ y, f y ∂ν) := by
  -- 指示関数の場合：`π(𝒳 × B) = ν(B)`。座標写像 `(x,y) ↦ y` は可測
  have h : ∀ B, MeasurableSet B → ν B = π (Prod.snd ⁻¹' B) := fun B hB => by
    rw [← univ_prod, hν B hB]
  -- 指示関数 → 非負単関数 → 非負可測関数（単調収束定理）
  refine ⟨fun f hf => (lintegral_comp_of_preimage measurable_snd h f hf).symm, ?_⟩
  -- 可積分な場合：`f = f⁺ - f⁻`
  intro f hf _
  exact ((integral_comp_of_preimage measurable_snd h f hf).2).symm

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
  refine ⟨⟨μ.prod ν, ⟨inferInstance, fun A B hA hB => Measure.prod_prod A B⟩, ?_⟩,
    inferInstance, fun A B _ _ => Measure.prod_prod A B, fun f hf => ⟨hf.lintegral_prod_right',
      hf.lintegral_prod_left', lintegral_prod f hf.aemeasurable,
      lintegral_prod_symm f hf.aemeasurable⟩⟩
  rintro ρ ⟨_, hρ⟩
  exact (Measure.prod_eq fun A B hA hB => hρ A B hA hB).symm

end

end Wasserstein
