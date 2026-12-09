import Wasserstein.Foundations.Measure

/-!
# 付録：確率測度の弱収束と tightness（tex: §確率測度の弱収束と tightness）
-/

open MeasureTheory Set Filter Topology
open scoped ENNReal NNReal

namespace Wasserstein

variable {X : Type*} [MetricSpace X] [MeasurableSpace X] [BorelSpace X]

/-- **[tex: thm:meas-cb-determines]** 有界連続関数による確率測度の判定。 -/
theorem eq_of_integral_Cb (η ρ : Measure X) [IsProbabilityMeasure η] [IsProbabilityMeasure ρ]
    (h : ∀ f ∈ Cb X, ∫ x, f x ∂η = ∫ x, f x ∂ρ) : η = ρ := by
  -- tex: 閉集合 F を任意に取り，η(F) = ρ(F) を示す
  have hclosed : ∀ F : Set X, IsClosed F → η F = ρ F := by
    intro F hF
    -- tex: F = ∅ のときは自明
    rcases F.eq_empty_or_nonempty with rfl | hFne
    · simp
    -- tex: f_n(x) := max{1 - n d(x,F), 0}（補題 lem:meas-closed-approx）
    obtain ⟨hcont, hbd, -, hlim⟩ := closed_approx hFne hF
    let f : ℕ → X → ℝ := fun n x => max (1 - n * distToSet x F) 0
    have hbound : ∀ n x, |f n x| ≤ 1 := fun n x => by
      rw [abs_of_nonneg (hbd n x).1]; exact (hbd n x).2
    -- tex: f_n は連続で 0 ≤ f_n ≤ 1 だから f_n ∈ C_b(𝒳)
    have hCb : ∀ n, f n ∈ Cb X := fun n => ⟨hcont n, 1, hbound n⟩
    have hmeas : ∀ n, Measurable (f n) := fun n => (hcont n).measurable
    -- tex: 有界収束定理（thm:meas-bounded-convergence）と f_n → 1_F
    have hη := (bounded_convergence η f (indicatorOne F) hmeas hlim 1 hbound).2
    have hρ := (bounded_convergence ρ f (indicatorOne F) hmeas hlim 1 hbound).2
    rw [integral_indicatorOne η hF.measurableSet] at hη
    rw [integral_indicatorOne ρ hF.measurableSet] at hρ
    -- tex: 仮定より ∫ f_n dη = ∫ f_n dρ
    have hη' : Tendsto (fun n => ∫ x, f n x ∂ρ) atTop (𝓝 (η F).toReal) :=
      hη.congr fun n => h _ (hCb n)
    have : (η F).toReal = (ρ F).toReal := tendsto_nhds_unique hη' hρ
    exact (ENNReal.toReal_eq_toReal_iff' (measure_ne_top _ _) (measure_ne_top _ _)).1 this
  -- tex: 閉集合全体は Borel(𝒳) を生成する π-系であり，η(𝒳) = ρ(𝒳) = 1。
  -- 一致定理（thm:meas-uniqueness）より η = ρ
  have closed_pi : IsPiSystemTex {F : Set X | IsClosed F} :=
    ⟨⟨∅, isClosed_empty⟩, fun A hA B hB => IsClosed.inter hA hB⟩
  have closed_gen : (inferInstance : MeasurableSpace X) =
      MeasurableSpace.generateFrom {F : Set X | IsClosed F} := by
    rw [‹BorelSpace X›.measurable_eq, borel_eq_generateFrom_isClosed]
  exact measure_eq_of_piSystem {F : Set X | IsClosed F} closed_gen closed_pi η ρ (by simp)
    (fun A hA => hclosed A hA)

variable [CompleteSpace X] [TopologicalSpace.SeparableSpace X]

-- C_b の元と Mathlib の有界連続関数 `X →ᵇ ℝ` の対応
omit [MeasurableSpace X] [BorelSpace X] [CompleteSpace X] [TopologicalSpace.SeparableSpace X] in
private lemma mem_Cb_iff (f : X → ℝ) : f ∈ Cb X ↔ ∃ g : BoundedContinuousFunction X ℝ, ⇑g = f := by
  constructor
  · rintro ⟨hc, M, hM⟩
    exact ⟨BoundedContinuousFunction.ofNormedAddCommGroup f hc M
      (fun x => by rw [Real.norm_eq_abs]; exact hM x), rfl⟩
  · rintro ⟨g, rfl⟩
    exact ⟨g.continuous, ‖g‖, fun x => by rw [← Real.norm_eq_abs]; exact g.norm_coe_le_norm x⟩

-- tex の弱収束と `ProbabilityMeasure X` の位相での収束の対応
omit [CompleteSpace X] [TopologicalSpace.SeparableSpace X] in
private lemma weakConv_iff_tendsto (P : ℕ → ProbabilityMeasure X) (Q : ProbabilityMeasure X) :
    WeakConv (fun n => (P n : Measure X)) (Q : Measure X) ↔ Tendsto P atTop (𝓝 Q) := by
  rw [ProbabilityMeasure.tendsto_iff_forall_integral_tendsto]
  constructor
  · intro h g
    exact h g ((mem_Cb_iff g).2 ⟨g, rfl⟩)
  · intro h f hf
    obtain ⟨g, rfl⟩ := (mem_Cb_iff f).1 hf
    exact h g

-- tex の tight と Mathlib の `IsTightMeasureSet` の対応
omit [CompleteSpace X] [TopologicalSpace.SeparableSpace X] in
private lemma isTight_iff_isTightMeasureSet (F : Set (Measure X)) :
    IsTight F ↔ IsTightMeasureSet F := by
  rw [isTightMeasureSet_iff_exists_isCompact_measure_compl_le]
  constructor
  · intro h ε hε
    rcases eq_or_ne ε ⊤ with rfl | hne
    · exact ⟨∅, isCompact_empty, fun _ _ => le_top⟩
    obtain ⟨K, hK, hKF⟩ := h ε.toReal (ENNReal.toReal_pos hε.ne' hne)
    refine ⟨K, hK, fun μ hμ => ?_⟩
    have := hKF μ hμ
    rwa [← compl_eq_univ_sdiff, ENNReal.ofReal_toReal hne] at this
  · intro h ε hε
    obtain ⟨K, hK, hKF⟩ := h (ENNReal.ofReal ε) (ENNReal.ofReal_pos.2 hε)
    exact ⟨K, hK, fun μ hμ => by rw [← compl_eq_univ_sdiff]; exact hKF μ hμ⟩

/-- **[tex: thm:meas-prokhorov]**（既知）Prokhorov の定理。Polish 空間 `𝒳` 上の確率測度の族 `F` について，
1. `F` 内の任意の列は弱収束する部分列をもつ（極限は `𝒫(𝒳)` の元），
2. `F` は tight，
は同値である。 -/
theorem prokhorov (ℱ : Set (Measure X)) (hF : ℱ ⊆ Prob X) :
    (∀ η : ℕ → Measure X, (∀ k, η k ∈ ℱ) →
      ∃ φ : ℕ → ℕ, StrictMono φ ∧ ∃ η' ∈ Prob X, WeakConv (fun j => η (φ j)) η') ↔
    IsTight ℱ := by
  -- ℱ を `ProbabilityMeasure X` の部分集合 S とみる
  set S : Set (ProbabilityMeasure X) := {P | (P : Measure X) ∈ ℱ} with hS
  have hSF : {((P : ProbabilityMeasure X) : Measure X) | P ∈ S} = ℱ := by
    ext μ
    constructor
    · rintro ⟨P, hP, rfl⟩
      exact hP
    · intro hμ
      exact ⟨⟨μ, hF hμ⟩, hμ, rfl⟩
  rw [isTight_iff_isTightMeasureSet]
  constructor
  · -- (1 ⇒ 2)：閉包 closure S がコンパクトであることを示し，Mathlib の Prokhorov（逆向き）を使う
    intro h
    rw [← hSF]
    apply isTightMeasureSet_of_isCompact_closure
    let _ := TopologicalSpace.pseudoMetrizableSpacePseudoMetric (ProbabilityMeasure X)
    apply IsSeqCompact.isCompact
    intro y hy
    -- closure S の点列 y を S の点列 z で近似する
    have : ∀ n : ℕ, ∃ z ∈ S, dist (y n) z < 1 / ((n : ℝ) + 1) := fun n =>
      Metric.mem_closure_iff.1 (hy n) _ Nat.one_div_pos_of_nat
    choose z hzS hz using this
    obtain ⟨φ, hφ, η', hη', hconv⟩ := h (fun k => (z k : Measure X)) hzS
    let Q : ProbabilityMeasure X := ⟨η', hη'⟩
    have hzQ : Tendsto (z ∘ φ) atTop (𝓝 Q) := (weakConv_iff_tendsto (z ∘ φ) Q).1 hconv
    refine ⟨Q, mem_closure_of_tendsto hzQ (Eventually.of_forall fun j => hzS (φ j)), φ, hφ, ?_⟩
    refine hzQ.congr_dist ?_
    refine squeeze_zero (fun _ => dist_nonneg)
      (fun j => (dist_comm _ _).le.trans (hz (φ j)).le) ?_
    exact (tendsto_one_div_add_atTop_nhds_zero_nat).comp hφ.tendsto_atTop
  · -- (2 ⇒ 1)：Mathlib の Prokhorov により closure S はコンパクト，したがって点列コンパクト
    intro hT η hηF
    have hcomp : IsCompact (closure S) :=
      isCompact_closure_of_isTightMeasureSet (by rw [hSF]; exact hT)
    let P : ℕ → ProbabilityMeasure X := fun k => ⟨η k, hF (hηF k)⟩
    obtain ⟨Q, -, φ, hφ, hPQ⟩ :=
      hcomp.isSeqCompact (x := P) (fun k => subset_closure (show (P k : Measure X) ∈ ℱ from hηF k))
    exact ⟨φ, hφ, (Q : Measure X), Q.2, (weakConv_iff_tendsto (P ∘ φ) Q).2 hPQ⟩

/-- **[tex: lem:meas-single-tight]** Polish 空間上の一つの確率測度の tightness（補足の直接証明）。 -/
theorem single_tight (μ : Measure X) [IsProbabilityMeasure μ] : IsTight {μ} := by
  intro ε hε
  rcases isEmpty_or_nonempty X with hX | hX
  · exact ⟨∅, isCompact_empty, fun η _ => by simp [Set.univ_eq_empty_iff.2 hX]⟩
  -- tex: 可算稠密集合 {x_1, x_2, …} を取る
  obtain ⟨xs, hxs⟩ := TopologicalSpace.exists_dense_seq X
  -- 以下 tex の n ≥ 1 を n + 1 (n ≥ 0) と書く。半径 r_n := 1/(n+1)，許容誤差
  -- δ_n := ε/2^{n+1} とする
  let r : ℕ → ℝ := fun n => 1 / ((n : ℝ) + 1)
  have _hrpos : ∀ n, 0 < r n := fun n => Nat.one_div_pos_of_nat
  let δ : ℕ → ℝ := fun n => ε / 2 ^ (n + 1)
  have _hδpos : ∀ n, 0 < δ n := fun n => by positivity
  have _hδeq : ∀ n, δ n = ε / 2 / 2 ^ n := fun n => by simp only [δ]; ring
  -- 有限個の開球の合併 B n m := ⋃_{j<m} B_{r_n}(x_j)
  let B : ℕ → ℕ → Set X := fun n m => ⋃ j ∈ Finset.range m, Metric.ball (xs j) (r n)
  have _hBmeas : ∀ n m, MeasurableSet (B n m) := fun n m =>
    Finset.measurableSet_biUnion _ fun j _ => measurableSet_ball
  -- tex: 𝒳 = ⋃_j B_{1/n}(x_j) なので，単調収束定理を有限合併の指示関数に用いると μ(B n m) → 1
  have hBlim : ∀ n, Tendsto (fun m => μ (B n m)) atTop (𝓝 1) := by
    intro n
    have _hmct := mct μ (fun m => (B n m).indicator 1) (fun _ => 1)
      (fun m => measurable_one.indicator (_hBmeas n m))
      (fun x m m' hmm' => Set.indicator_le_indicator_of_subset
        (fun y hy => by
          simp only [B, Set.mem_iUnion, Finset.mem_range] at hy ⊢
          obtain ⟨j, hj, hy⟩ := hy
          exact ⟨j, by omega, hy⟩)
        (fun _ => by simp) x)
      (fun x => by
        obtain ⟨j, hj⟩ := (Metric.denseRange_iff.1 hxs) x (r n) (_hrpos n)
        refine tendsto_const_nhds.congr' ?_
        filter_upwards [eventually_gt_atTop j] with m hm
        have : x ∈ B n m := by
          simp only [B, Set.mem_iUnion, Finset.mem_range]
          exact ⟨j, hm, by rw [Metric.mem_ball]; exact hj⟩
        simp [Set.indicator_of_mem this])
    simp only [lintegral_indicator_one (_hBmeas n _), lintegral_one, measure_univ] at _hmct
    exact _hmct
  -- tex: ある m_n で μ(⋃_{j ≤ m_n} B_{1/n}(x_j)) > 1 - ε 2^{-n}
  have hm : ∀ n, ∃ m, 1 - ENNReal.ofReal (δ n) < μ (B n m) := fun n =>
    ((hBlim n).eventually_const_lt (ENNReal.sub_lt_self ENNReal.one_ne_top one_ne_zero
      (ENNReal.ofReal_pos.2 (_hδpos n)).ne')).exists
  choose m hm using hm
  -- tex: 閉集合 F_n := ⋃_{j ≤ m_n} {x | d(x,x_j) ≤ 1/n}，K := ⋂_n F_n
  let F : ℕ → Set X := fun n =>
    ⋃ j ∈ Finset.range (m n), Metric.closedBall (xs j) (r n)
  have hFclosed : ∀ n, IsClosed (F n) := fun n =>
    isClosed_biUnion_finset fun j _ => Metric.isClosed_closedBall
  let K : Set X := ⋂ n, F n
  -- 各 n で μ(𝒳 ∖ F_n) ≤ ε 2^{-(n+1)}
  have hFn : ∀ n, μ (univ \ F n) ≤ ENNReal.ofReal (δ n) := by
    intro n
    have hsub : B n (m n) ⊆ F n :=
      Set.biUnion_mono subset_rfl fun j _ => Metric.ball_subset_closedBall
    calc μ (univ \ F n) ≤ μ (univ \ B n (m n)) := measure_mono (sdiff_subset_sdiff_right hsub)
      _ = 1 - μ (B n (m n)) := by
          rw [measure_sdiff (subset_univ _) (_hBmeas n _).nullMeasurableSet (measure_ne_top _ _),
            measure_univ]
      _ ≤ ENNReal.ofReal (δ n) :=
          (ENNReal.sub_lt_of_sub_lt prob_le_one (Or.inl ENNReal.one_ne_top) (hm n)).le
  -- tex: 可算劣加法性より μ(𝒳 ∖ K) ≤ Σ_n ε 2^{-n} = ε
  have hKmass : μ (univ \ K) ≤ ENNReal.ofReal ε := by
    calc μ (univ \ K) = μ (⋃ n, univ \ F n) := by rw [Set.sdiff_iInter]
      _ ≤ ∑' n, μ (univ \ F n) := measure_iUnion_le _
      _ ≤ ∑' n, ENNReal.ofReal (δ n) := tsum_le_tsum hFn
      _ = ENNReal.ofReal ε := by
          simp_rw [_hδeq]
          rw [← ENNReal.ofReal_tsum_of_nonneg (fun n => by positivity) (summable_geometric_two' ε),
            tsum_geometric_two' ε]
  refine ⟨K, ?_, fun η hη => by rw [Set.mem_singleton_iff.1 hη]; exact hKmass⟩
  -- tex: K が compact であることを確かめる。tex の対角線論法（Cauchy 部分列を取り完備性で収束させる）を，
  -- 「K は全有界（各 F_n が半径 1/n の有限個の閉球で覆われる）かつ閉」と「𝒳 の完備性」で書き換える
  have hKclosed : IsClosed K := isClosed_iInter hFclosed
  have _hKtb : TotallyBounded K := by
    rw [Metric.totallyBounded_iff]
    intro e he
    obtain ⟨n, hn⟩ := exists_nat_one_div_lt he
    refine ⟨xs '' (Finset.range (m n) : Set ℕ), (Finset.finite_toSet _).image _, ?_⟩
    intro y hy
    have hyF : y ∈ F n := Set.mem_iInter.1 hy n
    simp only [F, Set.mem_iUnion, Finset.mem_range, Metric.mem_closedBall] at hyF
    obtain ⟨j, hj, hyj⟩ := hyF
    simp only [Set.mem_iUnion, Set.mem_image, Finset.coe_range, Set.mem_Iio, Metric.mem_ball]
    exact ⟨xs j, ⟨j, hj, rfl⟩, lt_of_le_of_lt hyj hn⟩
  exact _hKtb.isCompact_of_isClosed hKclosed

end Wasserstein
