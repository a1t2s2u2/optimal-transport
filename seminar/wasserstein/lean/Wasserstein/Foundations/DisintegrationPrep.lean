import Wasserstein.Foundations.Product

/-!
# 付録：測度分解のための準備（tex: §測度分解のための準備）

**[tex: rem:meas-compact-continuous]** `C(K)` は Mathlib の `C(K, ℝ)`，`‖f‖_∞` はその上限ノルム `‖f‖` で表す
（`compact_continuous_spec` で一致を確かめる）。
-/

open MeasureTheory Set Filter Topology
open scoped ENNReal NNReal

namespace Wasserstein

/-- 有限測度の連続性（上から）：可測な減少列 `T_n ↓ ∅` について `μ(T_n) → 0`。
`T_0 \ T_n ↑ T_0` の指示関数に単調収束定理を適用し，`μ(T_0) < ∞` を使う。 -/
private theorem measure_antitone_tendsto_zero {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    [IsFiniteMeasure μ] (T : ℕ → Set Ω) (hT : ∀ n, MeasurableSet (T n)) (hanti : Antitone T)
    (hempty : ⋂ n, T n = ∅) : Tendsto (fun n => μ (T n)) atTop (𝓝 0) := by
  -- `S_n := T_0 \ T_n` は単調増加で `T_0` に収束する
  have hS : ∀ n, MeasurableSet (T 0 \ T n) := fun n => (hT 0).diff (hT n)
  have hlim := mct μ (fun n => (T 0 \ T n).indicator 1) ((T 0).indicator 1)
    (fun n => measurable_one.indicator (hS n))
    (fun x m n hmn => indicator_le_indicator_of_subset
      (sdiff_subset_sdiff_right (hanti hmn)) (fun _ => by simp) x)
    (fun x => by
      by_cases hx : x ∈ T 0
      · -- `x ∉ T_N` となる `N` があり，`n ≥ N` で `x ∈ S_n`
        have : x ∉ ⋂ n, T n := by rw [hempty]; exact notMem_empty x
        obtain ⟨N, hN⟩ : ∃ N, x ∉ T N := by simpa [mem_iInter] using this
        refine tendsto_const_nhds.congr' (eventually_atTop.2 ⟨N, fun n hn => ?_⟩)
        have : x ∈ T 0 \ T n := ⟨hx, fun h => hN (hanti hn h)⟩
        simp [indicator_of_mem this, indicator_of_mem hx]
      · have : ∀ n, x ∉ T 0 \ T n := fun n h => hx h.1
        simp [indicator_of_notMem hx, indicator_of_notMem (this _)])
  simp only [lintegral_indicator_one (hS _), lintegral_indicator_one (hT 0)] at hlim
  -- `μ(T_n) = μ(T_0) - μ(T_0 \ T_n)`
  have heq : ∀ n, μ (T n) = μ (T 0) - μ (T 0 \ T n) := fun n => by
    rw [measure_sdiff (hanti (Nat.zero_le n)) (hT n).nullMeasurableSet (measure_ne_top μ _),
      ENNReal.sub_sub_cancel (measure_ne_top μ _) (measure_mono (hanti (Nat.zero_le n)))]
  rw [show (fun n => μ (T n)) = fun n => μ (T 0) - μ (T 0 \ T n) from funext heq]
  have := ENNReal.Tendsto.sub (tendsto_const_nhds (x := μ (T 0))) hlim
    (Or.inl (measure_ne_top μ _))
  rwa [tsub_self] at this

/-- 注意 rem:meas-borel-product（3因子の場合）：矩形集合 `A × B × C` は `X × Y × Z` の直積 σ-代数を生成する。
各座標写像が矩形集合の生成する σ-代数について可測であることを確かめる（2因子の場合の繰り返し）。 -/
private theorem rect3_generate {X Y Z : Type*} [MeasurableSpace X] [MeasurableSpace Y]
    [MeasurableSpace Z] :
    (inferInstance : MeasurableSpace (X × Y × Z)) = MeasurableSpace.generateFrom
      {S | ∃ A B C, MeasurableSet A ∧ MeasurableSet B ∧ MeasurableSet C ∧ S = A ×ˢ B ×ˢ C} := by
  set G := MeasurableSpace.generateFrom
    {S : Set (X × Y × Z) | ∃ A B C, MeasurableSet A ∧ MeasurableSet B ∧ MeasurableSet C ∧
      S = A ×ˢ B ×ˢ C} with hG
  apply le_antisymm
  · refine sup_le ?_ ?_
    · rw [MeasurableSpace.comap_le_iff_le_map]
      intro A hA
      show MeasurableSet[G] (Prod.fst ⁻¹' A)
      exact MeasurableSpace.measurableSet_generateFrom
        ⟨A, univ, univ, hA, .univ, .univ, by ext; simp⟩
    · rw [MeasurableSpace.comap_le_iff_le_map]
      refine sup_le ?_ ?_
      · rw [MeasurableSpace.comap_le_iff_le_map]
        intro B hB
        show MeasurableSet[G] (Prod.snd ⁻¹' (Prod.fst ⁻¹' B))
        exact MeasurableSpace.measurableSet_generateFrom
          ⟨univ, B, univ, .univ, hB, .univ, by ext; simp⟩
      · rw [MeasurableSpace.comap_le_iff_le_map]
        intro C hC
        show MeasurableSet[G] (Prod.snd ⁻¹' (Prod.snd ⁻¹' C))
        exact MeasurableSpace.measurableSet_generateFrom
          ⟨univ, univ, C, .univ, .univ, hC, by ext; simp⟩
  · refine MeasurableSpace.generateFrom_le ?_
    rintro _ ⟨A, B, C, hA, hB, hC, rfl⟩
    exact hA.prod (hB.prod hC)

section Compact

variable {K : Type*} [MetricSpace K] [CompactSpace K] [Nonempty K]

/-- **[tex: rem:meas-compact-continuous]** `‖f‖_∞ = sup_{x∈K} |f(x)|` は有限で，
`f⁺ := max{f,0}`，`f⁻ := max{-f,0}` は連続，非負で `f = f⁺ - f⁻`。 -/
theorem compact_continuous_spec (f : C(K, ℝ)) :
    ‖f‖ = ⨆ x, |f x| ∧ BddAbove (range fun x => |f x|) ∧
    Continuous (fun x => max (f x) 0) ∧ Continuous (fun x => max (-f x) 0) ∧
    (∀ x, 0 ≤ max (f x) 0 ∧ 0 ≤ max (-f x) 0 ∧ f x = max (f x) 0 - max (-f x) 0) := by
  refine ⟨by simpa [Real.norm_eq_abs] using ContinuousMap.norm_eq_iSup_norm f,
    (isCompact_range (continuous_abs.comp f.continuous)).bddAbove, by fun_prop, by fun_prop,
    fun x => ⟨le_max_right _ _, le_max_right _ _, (max_zero_sub_max_neg_zero_eq_self (f x)).symm⟩⟩

/-- **[tex: thm:meas-ck-separable]** `C(K)` の可分性。さらに定数関数 `1` を含み，有理係数の線形結合について閉じた
可算稠密集合が存在する。 -/
theorem ck_separable :
    TopologicalSpace.SeparableSpace C(K, ℝ) ∧
    ∃ 𝒞 : Set C(K, ℝ), 𝒞.Countable ∧ Dense 𝒞 ∧ (1 : C(K, ℝ)) ∈ 𝒞 ∧
      ∀ f ∈ 𝒞, ∀ g ∈ 𝒞, ∀ a b : ℚ, (a : ℝ) • f + (b : ℝ) • g ∈ 𝒞 := by
  classical
  -- 各 `n` について，compact 性により半径 `1/(n+1)` の開球による有限被覆 `K = ⋃_j B(x_{n,j})` を取る
  have hcov : ∀ n : ℕ, ∃ t : Finset K,
      (univ : Set K) ⊆ ⋃ x ∈ t, Metric.ball x (1 / (n + 1 : ℝ)) := by
    intro n
    obtain ⟨t, -, ht, hc⟩ := finite_cover_balls_of_compact (isCompact_univ (X := K))
      (e := 1 / (n + 1 : ℝ)) (by positivity)
    exact ⟨ht.toFinset, by simpa using hc⟩
  choose t ht using hcov
  -- `ψ_{n,j}(x) := max{1/n - d(x, x_{n,j}), 0}`
  let ψ : ℕ → K → K → ℝ := fun n c x => max (1 / (n + 1 : ℝ) - dist x c) 0
  have hψc : ∀ n c, Continuous (ψ n c) := fun n c => by
    simp only [ψ]; fun_prop
  have hψ0 : ∀ n c x, 0 ≤ ψ n c x := fun _ _ _ => le_max_right _ _
  have hψpos : ∀ n c x, 0 < ψ n c x ↔ dist x c < 1 / (n + 1 : ℝ) := by
    intro n c x; simp only [ψ, lt_max_iff, lt_irrefl, or_false, sub_pos]
  -- 被覆の取り方から分母 `Σ_i ψ_{n,i}(x)` は正
  have hS : ∀ n x, 0 < ∑ c ∈ t n, ψ n c x := by
    intro n x
    obtain ⟨c, hc, hxc⟩ : ∃ c ∈ t n, dist x c < 1 / (n + 1 : ℝ) := by
      have := ht n (mem_univ x); simpa using this
    exact Finset.sum_pos' (fun c _ => hψ0 n c x) ⟨c, hc, (hψpos n c x).2 hxc⟩
  -- `φ_{n,j} := ψ_{n,j} / Σ_i ψ_{n,i}`（添字は `(n, x_{n,j})`）
  obtain ⟨φ, hφapp⟩ : ∃ φ : ℕ → K → C(K, ℝ),
      ∀ n c x, φ n c x = ψ n c x / ∑ c' ∈ t n, ψ n c' x :=
    ⟨fun n c => ⟨fun x => ψ n c x / ∑ c' ∈ t n, ψ n c' x,
      (hψc _ _).div (continuous_finsetSum _ fun c' _ => hψc _ _) (fun x => (hS _ x).ne')⟩,
      fun _ _ _ => rfl⟩
  have hφ0 : ∀ n c x, 0 ≤ φ n c x := fun n c x => by
    rw [hφapp]; exact div_nonneg (hψ0 _ _ _) (hS _ _).le
  -- `Σ_j φ_{n,j} = 1`
  have hφsum : ∀ n x, ∑ c ∈ t n, φ n c x = 1 := by
    intro n x
    simp only [hφapp]
    rw [← Finset.sum_div, div_self (hS n x).ne']
  -- `φ_{n,j}(x) > 0` ならば `d(x, x_{n,j}) < 1/n`
  have hφpos : ∀ n c x, 0 < φ n c x → dist x c < 1 / (n + 1 : ℝ) := by
    intro n c x h
    rw [hφapp] at h
    exact (hψpos _ _ _).1 ((div_pos_iff_of_pos_right (hS _ _)).1 h)
  -- `𝒞`：`φ_{n,j}` の有理係数の有限線形結合の全体
  obtain ⟨𝒞, h𝒞⟩ : ∃ 𝒞 : Set C(K, ℝ),
      𝒞 = (Submodule.span ℚ (range fun i : (Σ n : ℕ, t n) => φ i.1 i.2) : Set C(K, ℝ)) :=
    ⟨_, rfl⟩
  have hmem : ∀ n, ∀ c ∈ t n, φ n c ∈ 𝒞 := by
    subst h𝒞
    intro n c hc
    exact Submodule.subset_span ⟨⟨n, ⟨c, hc⟩⟩, rfl⟩
  -- `φ_{n,j}` は可算個なので `𝒞` も可算
  have hcount : 𝒞.Countable := by
    subst h𝒞
    exact Set.countable_coe_iff.mp
      (inferInstance : Countable (Submodule.span ℚ (range fun i : (Σ n : ℕ, t n) => φ i.1 i.2)))
  -- 有理係数の線形結合について閉じている
  have hlin : ∀ f ∈ 𝒞, ∀ g ∈ 𝒞, ∀ a b : ℚ, (a : ℝ) • f + (b : ℝ) • g ∈ 𝒞 := by
    subst h𝒞
    intro f hf g hg a b
    rw [Rat.cast_smul_eq_qsmul ℝ a f, Rat.cast_smul_eq_qsmul ℝ b g]
    exact Submodule.add_mem _ (Submodule.smul_mem _ a hf) (Submodule.smul_mem _ b hg)
  -- `1 = Σ_j φ_{0,j} ∈ 𝒞`
  have hone : (1 : C(K, ℝ)) ∈ 𝒞 := by
    have : (1 : C(K, ℝ)) = ∑ c ∈ t 0, φ 0 c := by
      ext x; rw [ContinuousMap.sum_apply, hφsum 0 x]; rfl
    rw [this]
    subst h𝒞
    exact Submodule.sum_mem _ fun c hc => hmem 0 c hc
  -- 稠密性
  have hdense : Dense 𝒞 := by
    rw [Metric.dense_iff]
    intro f r hr
    set ε := r / 2 with hεdef
    have hε : 0 < ε := by positivity
    -- `f` の一様連続性から，`d(x,z) < 1/n` のとき `|f(x) - f(z)| < ε/2`
    obtain ⟨δ, hδ, hfδ⟩ := Metric.uniformContinuous_iff.1
      (CompactSpace.uniformContinuous_of_continuous f.continuous) (ε / 2) (by positivity)
    obtain ⟨n, hn⟩ := exists_nat_one_div_lt hδ
    -- 有理数 `q_j` を `|q_j - f(x_{n,j})| < ε/2` となるように選ぶ
    choose q hq using fun c : K => exists_rat_btwn (show f c - ε / 2 < f c + ε / 2 by linarith)
    -- `g := Σ_j q_j φ_{n,j} ∈ 𝒞`
    set g : C(K, ℝ) := ∑ c ∈ t n, ((q c : ℚ) : ℝ) • φ n c with hgdef
    have hg𝒞 : g ∈ 𝒞 := by
      subst h𝒞
      exact Submodule.sum_mem _ fun c hc => by
        rw [Rat.cast_smul_eq_qsmul ℝ]; exact Submodule.smul_mem _ _ (hmem n c hc)
    have hgapp : ∀ x, g x = ∑ c ∈ t n, (q c : ℝ) * φ n c x := fun x => by
      simp [hgdef, ContinuousMap.sum_apply]
    have hfg : dist f g ≤ ε := by
      rw [ContinuousMap.dist_le hε.le]
      intro x
      -- `f(x) - g(x) = Σ_j φ_{n,j}(x) (f(x) - q_j)`
      have key : f x - g x = ∑ c ∈ t n, φ n c x * (f x - q c) := by
        rw [hgapp x]
        simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hφsum, one_mul]
        congr 1
        exact Finset.sum_congr rfl fun _ _ => mul_comm _ _
      -- 正の重みをもつ項だけを見れば，各項は `φ_{n,j}(x) ε` 以下
      have hterm : ∀ c ∈ t n, |φ n c x * (f x - q c)| ≤ φ n c x * ε := by
        intro c hc
        rw [abs_mul, abs_of_nonneg (hφ0 _ _ _)]
        rcases (hφ0 n c x).eq_or_lt with h0 | hpos
        · rw [← h0]; simp
        · refine mul_le_mul_of_nonneg_left ?_ (hφ0 _ _ _)
          have hxc : dist x c < δ := (hφpos n c x hpos).trans hn
          have h1 := hfδ hxc
          rw [Real.dist_eq] at h1
          have h2 := hq c
          rw [abs_le]; constructor <;> [skip; skip] <;>
            cases abs_lt.1 h1 <;> linarith [h2.1, h2.2]
      rw [Real.dist_eq, key]
      calc |∑ c ∈ t n, φ n c x * (f x - q c)|
          ≤ ∑ c ∈ t n, |φ n c x * (f x - q c)| := Finset.abs_sum_le_sum_abs _ _
        _ ≤ ∑ c ∈ t n, φ n c x * ε := Finset.sum_le_sum hterm
        _ = ε := by rw [← Finset.sum_mul, hφsum, one_mul]
    refine ⟨g, ?_, hg𝒞⟩
    rw [Metric.mem_ball, dist_comm]
    linarith
  exact ⟨⟨⟨𝒞, hcount, hdense⟩⟩, 𝒞, hcount, hdense, hone, hlin⟩

/-- **[tex: lem:meas-compact-regular]** compact 距離空間上の有限 Borel 測度の正則性。 -/
theorem compact_regular [MeasurableSpace K] [BorelSpace K] (μ : Measure K) [IsFiniteMeasure μ]
    (A : Set K) (hA : MeasurableSet A) (ε : ℝ) (hε : 0 < ε) :
    ∃ F U : Set K, IsClosed F ∧ IsOpen U ∧ F ⊆ A ∧ A ⊆ U ∧ μ (U \ F) < ENNReal.ofReal ε := by
  -- `𝓡`：任意の `ε > 0` に対して閉集合と開集合で近似できる Borel 集合の全体
  obtain ⟨ℛ, hℛ⟩ : ∃ ℛ : Set (Set K), ∀ A, A ∈ ℛ ↔ MeasurableSet A ∧ ∀ ε : ℝ, 0 < ε →
      ∃ F U : Set K, IsClosed F ∧ IsOpen U ∧ F ⊆ A ∧ A ⊆ U ∧ μ (U \ F) < ENNReal.ofReal ε :=
    ⟨{A | MeasurableSet A ∧ ∀ ε : ℝ, 0 < ε → ∃ F U : Set K,
      IsClosed F ∧ IsOpen U ∧ F ⊆ A ∧ A ⊆ U ∧ μ (U \ F) < ENNReal.ofReal ε}, fun A => Iff.rfl⟩
  -- 閉集合は `𝓡` に属する
  have hclosed : ∀ F, IsClosed F → F ∈ ℛ := by
    intro F hF
    refine (hℛ F).2 ⟨hF.measurableSet, fun ε hε => ?_⟩
    rcases F.eq_empty_or_nonempty with rfl | hne
    · -- 空集合
      exact ⟨∅, ∅, isClosed_empty, isOpen_empty, subset_rfl, subset_rfl, by simp [hε]⟩
    have hd := distToSet_spec hne
    -- `U_n := {x | d(x,F) < 1/n}`
    let U : ℕ → Set K := fun n => {x | distToSet x F < 1 / (n + 1 : ℝ)}
    have hUo : ∀ n, IsOpen (U n) := fun n => isOpen_lt hd.2.1 continuous_const
    have hFU : ∀ n, F ⊆ U n := fun n x hx => by
      show distToSet x F < _
      rw [(hd.2.2 hF x).2 hx]; exact Nat.one_div_pos_of_nat
    -- `U_n ↓ F` なので，有限性と単調収束定理から `μ(U_n \ F) → 0`
    have hlim : Tendsto (fun n => μ (U n \ F)) atTop (𝓝 0) := by
      refine measure_antitone_tendsto_zero μ _ (fun n => (hUo n).measurableSet.diff hF.measurableSet)
        ?_ ?_
      · intro m n hmn x hx
        refine ⟨?_, hx.2⟩
        show distToSet x F < _
        refine lt_of_lt_of_le hx.1 ?_
        have hmn' : (m : ℝ) + 1 ≤ n + 1 := by exact_mod_cast Nat.succ_le_succ hmn
        exact one_div_le_one_div_of_le (by positivity : (0 : ℝ) < m + 1) hmn'
      · refine eq_empty_iff_forall_notMem.2 fun x hx => ?_
        rw [mem_iInter] at hx
        apply (hx 0).2
        refine (hd.2.2 hF x).1 (le_antisymm ?_ (Real.iInf_nonneg fun _ => dist_nonneg))
        by_contra hpos
        push Not at hpos
        obtain ⟨n, hn⟩ := exists_nat_one_div_lt hpos
        exact lt_asymm (hx n).1 hn
    obtain ⟨n, hn⟩ := (hlim.eventually (gt_mem_nhds (ENNReal.ofReal_pos.2 hε))).exists
    exact ⟨F, U n, hF, hUo n, subset_rfl, hFU n, hn⟩
  -- 補集合について閉じている：`K \ U ⊆ K \ A ⊆ K \ F` で誤差は変わらない
  have hcompl : ∀ A ∈ ℛ, Aᶜ ∈ ℛ := by
    intro A hA
    obtain ⟨hAm, hA⟩ := (hℛ A).1 hA
    refine (hℛ _).2 ⟨hAm.compl, fun ε hε => ?_⟩
    obtain ⟨F, U, hF, hU, hFA, hAU, hμ⟩ := hA ε hε
    refine ⟨Uᶜ, Fᶜ, hU.isClosed_compl, hF.isOpen_compl, compl_subset_compl.2 hAU,
      compl_subset_compl.2 hFA, ?_⟩
    rwa [show Fᶜ \ Uᶜ = U \ F by rw [Set.sdiff_compl, Set.sdiff_eq, inter_comm]]
  -- 可算合併について閉じている
  have hunion : ∀ A : ℕ → Set K, (∀ j, A j ∈ ℛ) → ⋃ j, A j ∈ ℛ := by
    intro A hA
    have hA' := fun j => (hℛ (A j)).1 (hA j)
    have hAm : ∀ j, MeasurableSet (A j) := fun j => (hA' j).1
    refine (hℛ _).2 ⟨MeasurableSet.iUnion hAm, fun ε hε => ?_⟩
    -- `μ(U_j \ F_j) < ε 2^{-j-3}`（添字を `j ≥ 0` から始める）
    have hδ : ∀ j : ℕ, 0 < ε / 8 * (1 / 2) ^ j := fun j => by positivity
    choose F U hF hU hFA hAU hμ using fun j => (hA' j).2 _ (hδ j)
    have hsum : ∑' j, ENNReal.ofReal (ε / 8 * (1 / 2) ^ j) = ENNReal.ofReal (ε / 4) := by
      rw [← ENNReal.ofReal_tsum_of_nonneg (fun j => (hδ j).le)
        (summable_geometric_two.mul_left _), tsum_mul_left, tsum_geometric_two]
      ring_nf
    have htsum : ∑' j, μ (U j \ F j) ≤ ENNReal.ofReal (ε / 4) :=
      hsum ▸ ENNReal.tsum_le_tsum fun j => (hμ j).le
    -- `A^{(m)} := ⋃_{j<m} A_j ↑ A` なので `μ(A \ A^{(m)}) < ε/2` となる `m` を選ぶ
    let Am : ℕ → Set K := fun m => ⋃ j ∈ Finset.range m, A j
    have hlim : Tendsto (fun m => μ ((⋃ j, A j) \ Am m)) atTop (𝓝 0) := by
      refine measure_antitone_tendsto_zero μ _
        (fun m => (MeasurableSet.iUnion hAm).diff (Finset.measurableSet_biUnion _ fun j _ => hAm j))
        ?_ ?_
      · intro m n hmn x hx
        refine ⟨hx.1, fun h => hx.2 ?_⟩
        simp only [Am, mem_iUnion, Finset.mem_range] at h ⊢
        obtain ⟨j, hj, hxj⟩ := h
        exact ⟨j, lt_of_lt_of_le hj hmn, hxj⟩
      · refine eq_empty_iff_forall_notMem.2 fun x hx => ?_
        rw [mem_iInter] at hx
        obtain ⟨j, hj⟩ := mem_iUnion.1 (hx 0).1
        apply (hx (j + 1)).2
        simp only [Am, mem_iUnion, Finset.mem_range]
        exact ⟨j, Nat.lt_succ_self j, hj⟩
    obtain ⟨m, hm⟩ := (hlim.eventually (gt_mem_nhds
      (ENNReal.ofReal_pos.2 (by positivity : 0 < ε / 2)))).exists
    -- `F := ⋃_{j<m} F_j`，`U := ⋃_j U_j`
    refine ⟨⋃ j ∈ Finset.range m, F j, ⋃ j, U j,
      isClosed_biUnion_finset fun j _ => hF j, isOpen_iUnion hU, ?_, iUnion_mono hAU, ?_⟩
    · exact iUnion₂_subset fun j _ => (hFA j).trans (subset_iUnion A j)
    -- `μ(U \ F) ≤ μ(U \ A) + μ(A \ A^{(m)}) + Σ_{j<m} μ(A_j \ F_j)`
    have hsub : (⋃ j, U j) \ (⋃ j ∈ Finset.range m, F j) ⊆
        (⋃ j, U j \ F j) ∪ ((⋃ j, A j) \ Am m) ∪ ⋃ j ∈ Finset.range m, A j \ F j := by
      rintro x ⟨hxU, hxF⟩
      obtain ⟨j, hj⟩ := mem_iUnion.1 hxU
      by_cases hxA : x ∈ ⋃ j, A j
      · by_cases hxm : x ∈ Am m
        · right
          simp only [Am, mem_iUnion, Finset.mem_range] at hxm hxF ⊢
          obtain ⟨i, hi, hxi⟩ := hxm
          exact ⟨i, hi, hxi, fun h => hxF ⟨i, hi, h⟩⟩
        · left; right; exact ⟨hxA, hxm⟩
      · left; left
        exact mem_iUnion.2 ⟨j, hj, fun h => hxA (mem_iUnion.2 ⟨j, hFA j h⟩)⟩
    calc μ ((⋃ j, U j) \ (⋃ j ∈ Finset.range m, F j))
        ≤ μ (⋃ j, U j \ F j) + μ ((⋃ j, A j) \ Am m) +
            ∑ j ∈ Finset.range m, μ (A j \ F j) := by
          refine (measure_mono hsub).trans ((measure_union_le _ _).trans ?_)
          gcongr
          · exact measure_union_le _ _
          · exact measure_biUnion_finset_le _ _
      _ < ENNReal.ofReal (ε / 4) + ENNReal.ofReal (ε / 2) + ENNReal.ofReal (ε / 4) := by
          refine ENNReal.add_lt_add_of_lt_of_le (ENNReal.sum_ne_top.2 fun _ _ => measure_ne_top μ _) ?_ ?_
          · refine ENNReal.add_lt_add_of_le_of_lt (measure_ne_top μ _) ?_ hm
            exact (measure_iUnion_le _).trans htsum
          · refine le_trans (Finset.sum_le_sum fun j _ => measure_mono
              (sdiff_subset_sdiff_left (hAU j))) ?_
            exact (ENNReal.sum_le_tsum _).trans htsum
      _ = ENNReal.ofReal ε := by
          rw [← ENNReal.ofReal_add (by positivity) (by positivity),
            ← ENNReal.ofReal_add (by positivity) (by positivity)]
          ring_nf
  -- `𝓡` は閉集合（したがって開集合）を含む σ-代数なので，すべての Borel 集合を含む
  have hborel : ∀ B, MeasurableSet B → B ∈ ℛ := by
    intro B hB
    have hB' : MeasurableSet[MeasurableSpace.generateFrom {s : Set K | IsOpen s}] B := by
      rw [BorelSpace.measurable_eq (α := K)] at hB; exact hB
    refine MeasurableSpace.generateFrom_induction _ (fun s _ => s ∈ ℛ) ?_ ?_ ?_ ?_ B hB'
    · intro U hU _
      simpa using hcompl _ (hclosed _ (isClosed_compl_iff.2 hU))
    · exact hclosed ∅ isClosed_empty
    · intro t _ ht; exact hcompl t ht
    · intro f _ hR; exact hunion f hR
  exact ((hℛ A).1 (hborel A hA)).2 ε hε

end Compact

section

variable {X : Type*} [MetricSpace X] [MeasurableSpace X] [BorelSpace X]

/-- **[tex: lem:meas-countable-generator]** 可分距離空間には Borel σ-代数を生成する可算な π-系が存在する。 -/
theorem countable_generator [TopologicalSpace.SeparableSpace X] :
    ∃ ℰ : Set (Set X), ℰ.Countable ∧ IsPiSystemTex ℰ ∧
      (inferInstance : MeasurableSpace X) = MeasurableSpace.generateFrom ℰ := by
  -- `D ⊂ 𝒳`：可算稠密集合
  obtain ⟨D, hDc, hDd⟩ := TopologicalSpace.exists_countable_dense X
  -- `𝓤 := {B_q(z) | z ∈ D, q ∈ ℚ, q > 0}` は可算
  let 𝒰 : Set (Set X) := {B | ∃ z q, z ∈ D ∧ (0 : ℚ) < q ∧ B = Metric.ball z (q : ℝ)}
  have h𝒰c : 𝒰.Countable := by
    refine ((hDc.prod (Set.to_countable {q : ℚ | 0 < q})).image
      (fun p : X × ℚ => Metric.ball p.1 (p.2 : ℝ))).mono ?_
    rintro B ⟨z, q, hz, hq, rfl⟩
    exact ⟨(z, q), ⟨hz, hq⟩, rfl⟩
  -- `E`：`𝓤` の元の有限個の共通部分の全体
  let E : Set (Set X) := {S | ∃ t : Set (Set X), t.Finite ∧ t ⊆ 𝒰 ∧ S = ⋂₀ t}
  have hE𝒰 : ∀ B ∈ 𝒰, B ∈ E := fun B hB =>
    ⟨{B}, finite_singleton B, by simpa using hB, (sInter_singleton B).symm⟩
  have hEc : E.Countable := by
    refine ((Set.countable_ofPred_finite_subset h𝒰c).image (fun t => ⋂₀ t)).mono ?_
    rintro S ⟨t, ht, ht𝒰, rfl⟩
    exact ⟨t, ⟨ht, ht𝒰⟩, rfl⟩
  -- 開集合は `𝓤` の元の可算合併なので，`Borel(𝒳) ⊂ σ(E)`
  have borel_le : (inferInstance : MeasurableSpace X) ≤ MeasurableSpace.generateFrom E := by
    rw [BorelSpace.measurable_eq (α := X)]
    refine MeasurableSpace.generateFrom_le fun U hU => ?_
    have hUeq : U = ⋃₀ {B ∈ 𝒰 | B ⊆ U} := by
      refine Subset.antisymm (fun x hx => ?_) (sUnion_subset fun B hB => hB.2)
      obtain ⟨r, hr, hrU⟩ := Metric.isOpen_iff.1 hU x hx
      -- `d(x,z) < r/3`，`r/3 < q < 2r/3` と選ぶと `x ∈ B_q(z) ⊂ B_r(x) ⊂ U`
      obtain ⟨z, hzD, hxz⟩ := hDd.exists_dist_lt x (by positivity : 0 < r / 3)
      obtain ⟨q, hq1, hq2⟩ := exists_rat_btwn (show r / 3 < 2 * r / 3 by linarith)
      have hq0 : (0 : ℝ) < q := by linarith
      refine ⟨Metric.ball z q, ⟨⟨z, q, hzD, by exact_mod_cast hq0, rfl⟩, ?_⟩, ?_⟩
      · intro y hy
        apply hrU
        rw [Metric.mem_ball] at hy ⊢
        linarith [dist_triangle y z x, dist_comm x z]
      · rw [Metric.mem_ball]; linarith
    rw [hUeq]
    exact MeasurableSet.sUnion (h𝒰c.mono fun B hB => hB.1)
      fun B hB => MeasurableSpace.measurableSet_generateFrom (hE𝒰 B hB.1)
  -- `E` の元は開球の有限個の共通部分なので Borel 集合
  have le_borel : MeasurableSpace.generateFrom E ≤ (inferInstance : MeasurableSpace X) := by
    refine MeasurableSpace.generateFrom_le ?_
    rintro _ ⟨t, ht, ht𝒰, rfl⟩
    refine MeasurableSet.sInter ht.countable fun B hB => ?_
    obtain ⟨z, q, -, -, rfl⟩ := ht𝒰 hB
    exact Metric.isOpen_ball.measurableSet
  -- `E` は π-系
  have hEpi : IsPiSystemTex E := by
    refine ⟨⟨univ, ∅, finite_empty, empty_subset _, sInter_empty.symm⟩, ?_⟩
    rintro _ ⟨t, ht, ht𝒰, rfl⟩ _ ⟨t', ht', ht'𝒰, rfl⟩
    exact ⟨t ∪ t', ht.union ht', union_subset ht𝒰 ht'𝒰, (sInter_union t t').symm⟩
  exact ⟨E, hEc, hEpi, le_antisymm borel_le le_borel⟩

/-- **[tex: rem:meas-subspace-borel]** 閉部分空間 `K` の Borel 集合は，`𝒳` の Borel 集合で `K` に含まれるものと一致する。
（`K` 上の Borel σ-代数は部分距離空間としての Borel σ-代数で，Mathlib では部分型の可測空間構造である。） -/
theorem subspace_borel {K : Set X} (hK : IsClosed K) :
    (∀ S : Set K, MeasurableSet S ↔ MeasurableSet (Subtype.val '' S : Set X)) ∧
    (∀ A : Set X, A ⊆ K → (MeasurableSet A ↔ MeasurableSet (Subtype.val ⁻¹' A : Set K))) := by
  -- tex: 包含写像 i は連続なので Borel 可測
  have incl_measurable : Measurable (Subtype.val : K → X) := continuous_subtype_val.measurable
  -- tex: {A ∈ 𝓑(𝒳) | A ⊂ K} は K 上の σ-代数で K の開集合をすべて含むので，𝓑(K) の元の像は 𝒳 の Borel 集合
  have image_measurable : ∀ S : Set K, MeasurableSet S → MeasurableSet (Subtype.val '' S : Set X) :=
    fun S hS => (MeasurableEmbedding.subtype_coe hK.measurableSet).measurableSet_image.2 hS
  -- tex: A ⊂ K ならば A = i(i⁻¹(A))
  have image_preimage : ∀ A : Set X, A ⊆ K → (Subtype.val '' (Subtype.val ⁻¹' A : Set K) : Set X) = A := by
    intro A hAK
    rw [image_preimage_eq_inter_range, Subtype.range_coe, inter_eq_left.2 hAK]
  have h1 : ∀ S : Set K, MeasurableSet S ↔ MeasurableSet (Subtype.val '' S : Set X) := by
    intro S
    refine ⟨image_measurable S, fun hS => ?_⟩
    rw [← preimage_image_eq S Subtype.val_injective]
    exact incl_measurable hS
  refine ⟨h1, fun A hAK => ⟨fun hA => incl_measurable hA, fun hA => ?_⟩⟩
  rw [← image_preimage A hAK]
  exact image_measurable _ hA

/-- **[tex: rem:meas-subspace-borel]** 閉部分空間上の Borel 測度は `A ↦ ρ(A ∩ K)` により `𝒳` 上の Borel 測度に延長できる。 -/
theorem subspace_extend {K : Set X} (hK : IsClosed K) (ρ : Measure K) :
    ∀ A : Set X, MeasurableSet A →
      Measure.map Subtype.val ρ A = ρ (Subtype.val ⁻¹' (A ∩ K)) := by
  intro A hA
  -- tex: i⁻¹(A) = i⁻¹(A ∩ K)
  have preimage_inter : (Subtype.val ⁻¹' A : Set K) = Subtype.val ⁻¹' (A ∩ K) := by
    rw [preimage_inter, Subtype.coe_preimage_self, inter_univ]
  rw [Measure.map_apply measurable_subtype_coe hA, preimage_inter]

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
  classical
  -- 矩形集合の族
  let 𝒮 : Set (Set (X × Y × Z)) := {S | ∃ A B C, MeasurableSet A ∧ MeasurableSet B ∧
    MeasurableSet C ∧ S = A ×ˢ B ×ˢ C}
  have hRpi : IsPiSystemTex 𝒮 := by
    refine ⟨⟨univ ×ˢ univ ×ˢ univ, univ, univ, univ, .univ, .univ, .univ, rfl⟩, ?_⟩
    rintro _ ⟨A, B, C, hA, hB, hC, rfl⟩ _ ⟨A', B', C', hA', hB', hC', rfl⟩
    exact ⟨A ∩ A', B ∩ B', C ∩ C', hA.inter hA', hB.inter hB', hC.inter hC',
      by rw [prod_inter_prod, prod_inter_prod]⟩
  -- 注意 rem:meas-borel-product：矩形集合は `𝒳 × 𝒴 × 𝒵` の σ-代数を生成する
  have hgen : (inferInstance : MeasurableSpace (X × Y × Z)) =
      MeasurableSpace.generateFrom 𝒮 := rect3_generate
  -- 各 `λ_y, δ_y, σ_y` は確率測度（したがって有限測度）
  have _hfin : ∀ y, SigmaFinite (lam y) ∧ SigmaFinite (Measure.dirac y) ∧ SigmaFinite (sig y) :=
    fun y => ⟨@IsFiniteMeasure.toSigmaFinite _ _ _ (by haveI := hlam y; infer_instance),
      @IsFiniteMeasure.toSigmaFinite _ _ _ inferInstance,
      @IsFiniteMeasure.toSigmaFinite _ _ _ (by haveI := hsig y; infer_instance)⟩
  -- `η_y := λ_y ⊗ δ_y ⊗ σ_y`
  let η : Y → Measure (X × Y × Z) := fun y => (lam y).prod ((Measure.dirac y).prod (sig y))
  have hηprob : ∀ y, IsProbabilityMeasure (η y) := fun y => by
    haveI := hlam y; haveI := hsig y; haveI := (_hfin y).1; haveI := (_hfin y).2.1; haveI := (_hfin y).2.2; dsimp only [η]; infer_instance
  have hηuniv : ∀ y, η y univ = 1 := fun y => (hηprob y).measure_univ
  -- 矩形上で `η_y(A × B × C) = λ_y(A) 1_B(y) σ_y(C)`
  have hηrect : ∀ y A B C, MeasurableSet A → MeasurableSet B → MeasurableSet C →
      η y (A ×ˢ B ×ˢ C) = lam y A * (B.indicator 1 y * sig y C) := by
    intro y A B C hA hB hC
    haveI := hlam y; haveI := hsig y; haveI := (_hfin y).1; haveI := (_hfin y).2.1; haveI := (_hfin y).2.2
    dsimp only [η]
    rw [Measure.prod_prod, Measure.prod_prod, (dirac_spec y).2 B hB]
  -- `y ↦ η_y(D)` が可測となる `D` の全体は λ-系
  let 𝒟 : Set (Set (X × Y × Z)) := {S | MeasurableSet S ∧ Measurable fun y => η y S}
  have h𝒟 : IsLambdaSystem 𝒟 := by
    refine ⟨⟨.univ, by simp only [hηuniv]; exact measurable_const⟩, ?_, ?_⟩
    · rintro S ⟨hS, hm⟩
      refine ⟨MeasurableSet.univ.diff hS, ?_⟩
      have : (fun y => η y (univ \ S)) = fun y => 1 - η y S := funext fun y => by
        haveI := hηprob y
        rw [← compl_eq_univ_diff, prob_compl_eq_one_sub hS]
      rw [this]; exact hm.const_sub 1
    · intro A hA hdisj
      refine ⟨MeasurableSet.iUnion fun n => (hA n).1, ?_⟩
      have : (fun y => η y (⋃ n, A n)) = fun y => ∑' n, η y (A n) :=
        funext fun y => measure_iUnion hdisj fun n => (hA n).1
      -- `Σ' = sup_N Σ_{n<N}`（有限和の単調極限）
      simp only [this, ENNReal.tsum_eq_iSup_nat]
      exact Measurable.iSup fun N => Finset.measurable_sum _ fun n _ => (hA n).2
  -- 矩形 `D = A × B × C` では `η_y(D) = λ_y(A) 1_B(y) σ_y(C)` は `y` の可測関数
  have hRD : 𝒮 ⊆ 𝒟 := by
    rintro _ ⟨A, B, C, hA, hB, hC, rfl⟩
    refine ⟨hA.prod (hB.prod hC), ?_⟩
    have : (fun y => η y (A ×ˢ B ×ˢ C)) = fun y => lam y A * (B.indicator 1 y * sig y C) :=
      funext fun y => hηrect y A B C hA hB hC
    rw [this]
    exact (hlamm A hA).mul ((measurable_const.indicator hB).mul (hsigm C hC))
  -- Dynkin の定理（定理 thm:meas-pi-lambda）：すべての可測集合 `D` で可測
  have hmeas : ∀ D, MeasurableSet D → Measurable fun y => η y D := by
    intro D hD
    have hD' : MeasurableSet[MeasurableSpace.generateFrom 𝒮] D := by rw [← hgen]; exact hD
    exact (pi_lambda 𝒮 𝒟 hRpi h𝒟 hRD D hD').2
  -- `γ(D) := ∫ η_y(D) dν(y)`。単調収束定理（項別積分）から可算加法性が従う
  obtain ⟨γ, hγ⟩ : ∃ γ : Measure (X × Y × Z), ∀ D, MeasurableSet D → γ D = ∫⁻ y, η y D ∂ν :=
    ⟨Measure.ofMeasurable (fun D _ => ∫⁻ y, η y D ∂ν) (by simp) (by
      intro f hf hdisj
      have : ∀ y, η y (⋃ i, f i) = ∑' i, η y (f i) := fun y => measure_iUnion hdisj hf
      simp only [this]
      exact lintegral_tsum fun n => (hmeas _ (hf n)).aemeasurable),
    fun D hD => Measure.ofMeasurable_apply D hD⟩
  -- 全質量は `1`
  have hγprob : IsProbabilityMeasure γ := ⟨by rw [hγ _ .univ]; simp [hηuniv]⟩
  -- 矩形上の値 `γ(A × B × C) = ∫_B λ_y(A) σ_y(C) dν(y)`
  have hγrect : ∀ A B C, MeasurableSet A → MeasurableSet B → MeasurableSet C →
      γ (A ×ˢ B ×ˢ C) = ∫⁻ y in B, lam y A * sig y C ∂ν := by
    intro A B C hA hB hC
    rw [hγ _ (hA.prod (hB.prod hC)), ← lintegral_indicator hB]
    refine lintegral_congr fun y => ?_
    rw [hηrect y A B C hA hB hC]
    by_cases hy : y ∈ B <;> simp [hy]
  refine ⟨γ, ⟨hγprob, hγrect⟩, ?_⟩
  -- 一意性：矩形上の値と有限測度の一致定理（定理 thm:meas-uniqueness）
  rintro γ' ⟨hγ'prob, hγ'rect⟩
  exact measure_eq_of_piSystem 𝒮 hgen hRpi γ' γ (by simp [measure_univ])
    (by rintro _ ⟨A, B, C, hA, hB, hC, rfl⟩; rw [hγ'rect A B C hA hB hC, hγrect A B C hA hB hC])

end Wasserstein
