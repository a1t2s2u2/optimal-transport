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

/-- **[tex: lem:meas-change-of-variables]** 変数変換公式・周辺積分公式の共通部分（非負可測関数）：
可測集合 `B` で `ν(B) = μ(T⁻¹(B))` ならば，指示関数 → 非負単関数 → 単調極限（単調収束定理）の順に
`∫ f dν = ∫ f ∘ T dμ`。 -/
theorem lintegral_comp_of_preimage {T : Ω → Ω'} (hT : Measurable T) {μ : Measure Ω}
    {ν : Measure Ω'} (h : ∀ B, MeasurableSet B → ν B = μ (T ⁻¹' B)) :
    ∀ f : Ω' → ℝ≥0∞, Measurable f → ∫⁻ y, f y ∂ν = ∫⁻ x, f (T x) ∂μ := by
  intro f hf
  refine Measurable.ennreal_induction
    (motive := fun f => ∫⁻ y, f y ∂ν = ∫⁻ x, f (T x) ∂μ) ?_ ?_ ?_ hf
  · -- `f = c 1_B` のとき：`1_B ∘ T = 1_{T⁻¹(B)}` だから両辺は `c ν(B) = c μ(T⁻¹(B))`
    intro c B hB
    have comp_indicator : ∀ x, B.indicator (fun _ => c) (T x) = (T ⁻¹' B).indicator (fun _ => c) x := by
      intro x; by_cases hx : T x ∈ B <;> simp [hx]
    have indicator_case : ∫⁻ y, B.indicator (fun _ => c) y ∂ν = c * ν B ∧ c * ν B = c * μ (T ⁻¹' B) ∧
        c * μ (T ⁻¹' B) = ∫⁻ x, (T ⁻¹' B).indicator (fun _ => c) x ∂μ :=
      ⟨lintegral_indicator_const hB c, by rw [h B hB], (lintegral_indicator_const (hT hB) c).symm⟩
    rw [funext comp_indicator, indicator_case.1, indicator_case.2.1, indicator_case.2.2]
  · -- 非負単関数のとき：積分の線形性
    intro f g _ hf hg ihf ihg
    have sum_case : ∫⁻ y, f y + g y ∂ν = ∫⁻ y, f y ∂ν + ∫⁻ y, g y ∂ν ∧
        ∫⁻ y, f y ∂ν + ∫⁻ y, g y ∂ν = ∫⁻ x, f (T x) ∂μ + ∫⁻ x, g (T x) ∂μ ∧
        ∫⁻ x, f (T x) ∂μ + ∫⁻ x, g (T x) ∂μ = ∫⁻ x, f (T x) + g (T x) ∂μ :=
      ⟨lintegral_add_left hf _, by rw [ihf, ihg],
        (lintegral_add_left (f := fun x => f (T x)) (hf.comp hT) _).symm⟩
    simp only [Pi.add_apply]
    rw [sum_case.1, sum_case.2.1, sum_case.2.2]
  · -- 非負可測関数のとき：単調列 `s_n ↑ f` に単調収束定理を両辺で適用
    intro s hs hmono ih
    have limit_left : Tendsto (fun n => ∫⁻ y, s n y ∂ν) atTop (𝓝 (∫⁻ y, ⨆ n, s n y ∂ν)) :=
      mct ν s (fun y => ⨆ n, s n y) hs (fun y m n hmn => hmono hmn y)
        (fun y => tendsto_atTop_iSup (fun m n hmn => hmono hmn y))
    have limit_right : Tendsto (fun n => ∫⁻ x, s n (T x) ∂μ) atTop (𝓝 (∫⁻ x, ⨆ n, s n (T x) ∂μ)) :=
      mct μ (fun n x => s n (T x)) (fun x => ⨆ n, s n (T x)) (fun n => (hs n).comp hT)
        (fun x m n hmn => hmono hmn (T x))
        (fun x => tendsto_atTop_iSup (fun m n hmn => hmono hmn (T x)))
    simp only [ih] at limit_left
    simpa using tendsto_nhds_unique limit_left limit_right

/-- **[tex: lem:meas-change-of-variables]** 変数変換公式・周辺積分公式の共通部分（実数値関数）：
`f = f⁺ - f⁻` と分解して非負の場合を適用する。 -/
theorem integral_comp_of_preimage {T : Ω → Ω'} (hT : Measurable T) {μ : Measure Ω}
    {ν : Measure Ω'} (h : ∀ B, MeasurableSet B → ν B = μ (T ⁻¹' B)) :
    ∀ f : Ω' → ℝ, Measurable f →
      (Integrable f ν ↔ Integrable (f ∘ T) μ) ∧ ∫ y, f y ∂ν = ∫ x, f (T x) ∂μ := by
  intro f hf
  have hl := lintegral_comp_of_preimage hT h
  -- 絶対収束の条件：`|f|` に非負の場合を適用
  have abs_case : ∫⁻ y, ‖f y‖ₑ ∂ν = ∫⁻ x, ‖f (T x)‖ₑ ∂μ := hl (fun y => ‖f y‖ₑ) hf.eNorm
  have integrable_iff : Integrable f ν ↔ Integrable (f ∘ T) μ := by
    constructor
    · rintro ⟨-, hfi⟩
      exact ⟨(hf.comp hT).aestronglyMeasurable, by
        rw [hasFiniteIntegral_def] at hfi ⊢; simpa [abs_case] using hfi⟩
    · rintro ⟨-, hfi⟩
      exact ⟨hf.aestronglyMeasurable, by
        rw [hasFiniteIntegral_def] at hfi ⊢; simpa [abs_case] using hfi⟩
  refine ⟨integrable_iff, ?_⟩
  -- `f⁺ = max{f,0}`，`f⁻ = max{-f,0}` のそれぞれに非負の場合を適用して差を取る
  have pos_part : ∫⁻ y, ENNReal.ofReal (f y) ∂ν = ∫⁻ x, ENNReal.ofReal (f (T x)) ∂μ :=
    hl (fun y => ENNReal.ofReal (f y)) (ENNReal.measurable_ofReal.comp hf)
  have neg_part : ∫⁻ y, ENNReal.ofReal (-f y) ∂ν = ∫⁻ x, ENNReal.ofReal (-f (T x)) ∂μ :=
    hl (fun y => ENNReal.ofReal (-f y)) (ENNReal.measurable_ofReal.comp hf.neg)
  by_cases hi : Integrable f ν
  · rw [integral_eq_lintegral_pos_part_sub_lintegral_neg_part hi,
      integral_eq_lintegral_pos_part_sub_lintegral_neg_part (f := fun x => f (T x)) (integrable_iff.1 hi),
      pos_part, neg_part]
  · rw [integral_undef hi, integral_undef (f := fun x => f (T x)) fun h' => hi (integrable_iff.2 h')]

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
      (Integrable f (Measure.map T μ) ↔ Integrable (f ∘ T) μ)) ∧
    (∀ f : Ω' → ℝ, Measurable f → Integrable (f ∘ T) μ →
      ∫ y, f y ∂(Measure.map T μ) = ∫ x, f (T x) ∂μ) := by
  -- 像測度の定義式 `(μ ∘ T⁻¹)(B) = μ(T⁻¹(B))`
  have h := (pushforward_spec hT μ).1
  exact ⟨lintegral_comp_of_preimage hT h, fun f hf => (integral_comp_of_preimage hT h f hf).1,
    fun f hf _ => (integral_comp_of_preimage hT h f hf).2⟩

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
  -- 矩形集合の生成する σ-代数は直積 σ-代数 `Borel(𝒳) ⊗ Borel(𝒴)`
  have hgen : MeasurableSpace.generateFrom
      {S : Set (X × Y) | ∃ A B, MeasurableSet A ∧ MeasurableSet B ∧ S = A ×ˢ B} =
      (inferInstance : MeasurableSpace (X × Y)) := by
    rw [← generateFrom_prod]
    congr 1
    ext S
    simp only [mem_image2, mem_ofPred_eq]
    constructor
    · rintro ⟨A, B, hA, hB, rfl⟩; exact ⟨A, hA, B, hB, rfl⟩
    · rintro ⟨A, hA, B, hB, rfl⟩; exact ⟨A, B, hA, hB, rfl⟩
  -- `Borel(𝒳 × 𝒴) ⊂ Borel(𝒳) ⊗ Borel(𝒴)`：
  -- 各因子の可算稠密集合を中心とする有理半径の開球を取り，その直積からなる可算族 `𝓤` の元の合併で
  -- 直積空間の任意の開集合を表す（補題 meas-countable-generator の証明と同じ開球の族）
  have h1 : borel (X × Y) ≤ (inferInstance : MeasurableSpace (X × Y)) := by
    obtain ⟨DX, hDXc, hDXd⟩ := TopologicalSpace.exists_countable_dense X
    obtain ⟨DY, hDYc, hDYd⟩ := TopologicalSpace.exists_countable_dense Y
    let 𝒰 : Set (Set (X × Y)) :=
      (fun p : (X × ℚ) × (Y × ℚ) => Metric.ball p.1.1 (p.1.2 : ℝ) ×ˢ Metric.ball p.2.1 (p.2.2 : ℝ)) ''
        ((DX ×ˢ {q : ℚ | 0 < q}) ×ˢ (DY ×ˢ {q : ℚ | 0 < q}))
    have h𝒰c : 𝒰.Countable :=
      ((hDXc.prod (Set.to_countable _)).prod (hDYc.prod (Set.to_countable _))).image _
    refine MeasurableSpace.generateFrom_le fun U hU => ?_
    have hUeq : U = ⋃₀ {B ∈ 𝒰 | B ⊆ U} := by
      refine Subset.antisymm (fun z hz => ?_) (sUnion_subset fun B hB => hB.2)
      obtain ⟨r, hr, hrU⟩ := Metric.isOpen_iff.1 hU z hz
      -- `d(z₁,a) < r/3`，`d(z₂,b) < r/3`，`r/3 < q < 2r/3` と選ぶと
      -- `z ∈ B_q(a) × B_q(b) ⊂ B_r(z) ⊂ U`（直積の距離は max 距離）
      obtain ⟨a, haD, hza⟩ := hDXd.exists_dist_lt z.1 (by positivity : 0 < r / 3)
      obtain ⟨b, hbD, hzb⟩ := hDYd.exists_dist_lt z.2 (by positivity : 0 < r / 3)
      obtain ⟨q, hq1, hq2⟩ := exists_rat_btwn (by linarith : r / 3 < 2 * r / 3)
      have hq0 : (0 : ℚ) < q := by exact_mod_cast (by linarith : (0 : ℝ) < q)
      refine ⟨_, ⟨⟨((a, q), (b, q)), ⟨⟨haD, hq0⟩, hbD, hq0⟩, rfl⟩, ?_⟩, ?_⟩
      · rintro ⟨x, y⟩ ⟨hx, hy⟩
        rw [Metric.mem_ball] at hx hy
        apply hrU
        rw [Metric.mem_ball, Prod.dist_eq, max_lt_iff]
        constructor
        · calc dist x z.1 ≤ dist x a + dist a z.1 := dist_triangle _ _ _
            _ < r := by rw [dist_comm] at hza; simp only at hx; linarith
        · calc dist y z.2 ≤ dist y b + dist b z.2 := dist_triangle _ _ _
            _ < r := by rw [dist_comm] at hzb; simp only at hy; linarith
      · refine ⟨?_, ?_⟩
        · rw [Metric.mem_ball]; simp only; linarith
        · rw [Metric.mem_ball]; simp only; linarith
    rw [hUeq]
    refine MeasurableSet.sUnion (h𝒰c.mono (sep_subset _ _)) fun B hB => ?_
    obtain ⟨p, -, rfl⟩ := hB.1
    exact measurableSet_ball.prod measurableSet_ball
  -- 逆に `(x,y) ↦ x`，`(x,y) ↦ y` は連続なので `A × 𝒴`，`𝒳 × B` は Borel 集合であり，
  -- その共通部分 `A × B` も Borel 集合である
  have h2 : (inferInstance : MeasurableSpace (X × Y)) ≤ borel (X × Y) := by
    rw [← hgen]
    refine MeasurableSpace.generateFrom_le ?_
    rintro _ ⟨A, B, hA, hB, rfl⟩
    have hfst : MeasurableSet[borel (X × Y)] (Prod.fst ⁻¹' A) := by
      borelize (X × Y)
      exact continuous_fst.measurable hA
    have hsnd : MeasurableSet[borel (X × Y)] (Prod.snd ⁻¹' B) := by
      borelize (X × Y)
      exact continuous_snd.measurable hB
    rw [← univ_prod, ← prod_univ] at *
    simpa [prod_inter_prod] using hfst.inter hsnd
  have heq : (inferInstance : MeasurableSpace (X × Y)) = borel (X × Y) := le_antisymm h2 h1
  -- 矩形集合の族は `(A × B) ∩ (A' × B') = (A ∩ A') × (B ∩ B')` より π-系
  have rect_pi : IsPiSystemTex
      {S : Set (X × Y) | ∃ A B, MeasurableSet A ∧ MeasurableSet B ∧ S = A ×ˢ B} := by
    refine ⟨⟨univ ×ˢ univ, univ, univ, MeasurableSet.univ, MeasurableSet.univ, rfl⟩, ?_⟩
    rintro _ ⟨A, B, hA, hB, rfl⟩ _ ⟨A', B', hA', hB', rfl⟩
    exact ⟨A ∩ A', B ∩ B', hA.inter hA', hB.inter hB', prod_inter_prod⟩
  exact ⟨by rw [hgen, heq], heq, rect_pi⟩

/-- **[tex: lem:meas-marginal-integral]** 周辺積分公式（第1周辺分布）。 -/
theorem marginal_integral_fst (π : Measure (X × Y)) [IsProbabilityMeasure π]
    (μ : Measure X) [IsProbabilityMeasure μ]
    (hμ : ∀ A, MeasurableSet A → π (A ×ˢ univ) = μ A) :
    (∀ f : X → ℝ≥0∞, Measurable f → ∫⁻ z, f z.1 ∂π = ∫⁻ x, f x ∂μ) ∧
    (∀ f : X → ℝ, Measurable f → Integrable f μ → ∫ z, f z.1 ∂π = ∫ x, f x ∂μ) := by
  -- 指示関数の場合：`π(A × 𝒴) = μ(A)`。座標写像 `(x,y) ↦ x` は可測
  have coord_measurable : Measurable (fun z : X × Y => z.1) := measurable_fst
  have indicator_case : ∀ A, MeasurableSet A →
      ∫⁻ z, A.indicator 1 z.1 ∂π = π (A ×ˢ univ) ∧ π (A ×ˢ univ) = μ A ∧
        μ A = ∫⁻ x, A.indicator 1 x ∂μ := by
    intro A hA
    refine ⟨?_, hμ A hA, (lintegral_indicator_one hA).symm⟩
    have e : (fun z : X × Y => A.indicator (1 : X → ℝ≥0∞) z.1) = (Prod.fst ⁻¹' A).indicator 1 := by
      ext z; by_cases hz : z.1 ∈ A <;> simp [hz]
    rw [e, lintegral_indicator_one (coord_measurable hA), ← prod_univ]
  have : ∀ A, MeasurableSet A → μ A = π (Prod.fst ⁻¹' A) := fun A hA => by
    rw [← prod_univ, hμ A hA]
  -- 指示関数 → 非負単関数 → 非負可測関数（単調収束定理）
  refine ⟨fun f hf => (lintegral_comp_of_preimage measurable_fst this f hf).symm, ?_⟩
  -- 可積分な場合：`f = f⁺ - f⁻`
  intro f hf _
  exact ((integral_comp_of_preimage measurable_fst this f hf).2).symm

/-- **[tex: lem:meas-marginal-integral]** 周辺積分公式（第2周辺分布）。 -/
theorem marginal_integral_snd (π : Measure (X × Y)) [IsProbabilityMeasure π]
    (ν : Measure Y) [IsProbabilityMeasure ν]
    (hν : ∀ B, MeasurableSet B → π (univ ×ˢ B) = ν B) :
    (∀ f : Y → ℝ≥0∞, Measurable f → ∫⁻ z, f z.2 ∂π = ∫⁻ y, f y ∂ν) ∧
    (∀ f : Y → ℝ, Measurable f → Integrable f ν → ∫ z, f z.2 ∂π = ∫ y, f y ∂ν) := by
  -- 指示関数の場合：`π(𝒳 × B) = ν(B)`。座標写像 `(x,y) ↦ y` は可測
  have coord_measurable : Measurable (fun z : X × Y => z.2) := measurable_snd
  have indicator_case : ∀ B, MeasurableSet B →
      ∫⁻ z, B.indicator 1 z.2 ∂π = π (univ ×ˢ B) ∧ π (univ ×ˢ B) = ν B ∧
        ν B = ∫⁻ y, B.indicator 1 y ∂ν := by
    intro B hB
    refine ⟨?_, hν B hB, (lintegral_indicator_one hB).symm⟩
    have e : (fun z : X × Y => B.indicator (1 : Y → ℝ≥0∞) z.2) = (Prod.snd ⁻¹' B).indicator 1 := by
      ext z; by_cases hz : z.2 ∈ B <;> simp [hz]
    rw [e, lintegral_indicator_one (coord_measurable hB), ← univ_prod]
  have : ∀ B, MeasurableSet B → ν B = π (Prod.snd ⁻¹' B) := fun B hB => by
    rw [← univ_prod, hν B hB]
  -- 指示関数 → 非負単関数 → 非負可測関数（単調収束定理）
  refine ⟨fun f hf => (lintegral_comp_of_preimage measurable_snd this f hf).symm, ?_⟩
  -- 可積分な場合：`f = f⁺ - f⁻`
  intro f hf _
  exact ((integral_comp_of_preimage measurable_snd this f hf).2).symm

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
