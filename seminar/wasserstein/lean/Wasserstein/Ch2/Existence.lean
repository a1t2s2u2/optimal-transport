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
theorem cost_lsc {p : ℝ} (hp : 1 ≤ p) (πs : ℕ → Measure (X × X)) (π : Measure (X × X))
    (hπ : ∀ k, IsProbabilityMeasure (πs k)) [IsProbabilityMeasure π]
    (hconv : WeakConv πs π) :
    cost p π ≤ liminf (fun k => cost p (πs k)) atTop := by
  have _hp0 : 0 ≤ p := by linarith
  -- d^p の大きい値を m で切り捨てた c_m := min{d^p, m}
  let c : ℕ → X × X → ℝ := fun m z => min (dist z.1 z.2 ^ p) m
  -- d は連続（注意 rem:wp-welldef）だから c_m は有界連続
  have _hgc : Continuous (fun z : X × X => dist z.1 z.2 ^ p) :=
    (continuous_fst.dist continuous_snd).rpow_const (fun _ => Or.inr _hp0)
  have _hcc : ∀ m, Continuous (c m) := fun m => _hgc.min continuous_const
  have _hc0 : ∀ m z, 0 ≤ c m z := fun m z =>
    le_min (Real.rpow_nonneg dist_nonneg _) (Nat.cast_nonneg m)
  have _hcm : ∀ m z, c m z ≤ m := fun m z => min_le_right _ _
  have hcCb : ∀ m, c m ∈ Cb (X × X) := fun m =>
    ⟨_hcc m, m, fun z => by rw [abs_of_nonneg (_hc0 m z)]; exact _hcm m z⟩
  -- 非負有界な c_m について，実数値の積分と `[0,∞]` 値の積分は一致する
  have _hconvert : ∀ (ρ : Measure (X × X)), IsProbabilityMeasure ρ → ∀ m : ℕ,
      ∫⁻ z, ENNReal.ofReal (c m z) ∂ρ = ENNReal.ofReal (∫ z, c m z ∂ρ) := by
    intro ρ hρ m
    rw [integral_eq_lintegral_of_nonneg_ae (Eventually.of_forall (_hc0 m))
      (_hcc m).aestronglyMeasurable, ENNReal.ofReal_toReal]
    apply ne_of_lt
    calc ∫⁻ z, ENNReal.ofReal (c m z) ∂ρ ≤ ∫⁻ _, (m : ℝ≥0∞) ∂ρ :=
          lintegral_mono fun z => by
            simpa using ENNReal.ofReal_le_ofReal (_hcm m z)
      _ < ∞ := by
          rw [lintegral_const, measure_univ, mul_one]
          exact ENNReal.natCast_lt_top m
  -- 各 m について ∫ c_m dπ = lim_k ∫ c_m dπ_k ≤ liminf_k ∫ d^p dπ_k
  have hstep : ∀ m, ∫⁻ z, ENNReal.ofReal (c m z) ∂π ≤ liminf (fun k => cost p (πs k)) atTop := by
    intro m
    -- 弱収束の定義から ∫ c_m dπ_k → ∫ c_m dπ
    have hlim : Tendsto (fun k => ∫⁻ z, ENNReal.ofReal (c m z) ∂(πs k)) atTop
        (𝓝 (∫⁻ z, ENNReal.ofReal (c m z) ∂π)) := by
      rw [_hconvert π inferInstance m]
      refine ((ENNReal.continuous_ofReal.tendsto _).comp (hconv _ (hcCb m))).congr
        (fun k => ?_)
      exact (_hconvert (πs k) (hπ k) m).symm
    rw [← hlim.liminf_eq]
    -- c_m ≤ d^p
    exact liminf_le_liminf (Eventually.of_forall fun k =>
      lintegral_mono fun z => ENNReal.ofReal_le_ofReal (min_le_left _ _))
  -- m を増やすと c_m は単調に増加して d^p に近づくので，単調収束定理を用いる
  have hmct : Tendsto (fun m => ∫⁻ z, ENNReal.ofReal (c m z) ∂π) atTop
      (𝓝 (∫⁻ z, ENNReal.ofReal (dist z.1 z.2 ^ p) ∂π)) := mct π (fun m z => ENNReal.ofReal (c m z)) (fun z => ENNReal.ofReal (dist z.1 z.2 ^ p))
    (fun m => ENNReal.measurable_ofReal.comp (_hcc m).measurable)
    (fun z m n hmn => ENNReal.ofReal_le_ofReal (min_le_min_left _ (Nat.cast_le.2 hmn)))
    (fun z => tendsto_const_nhds.congr' ((eventually_ge_atTop ⌈dist z.1 z.2 ^ p⌉₊).mono fun m hm => by
      simp only [c]
      rw [min_eq_left (le_trans (Nat.le_ceil _) (Nat.cast_le.2 hm))]))
  -- 右辺は m によらない
  exact le_of_tendsto' hmct hstep

end

/-- **[tex: lem:wp-plans-tight]** 輸送計画の tightness（Villani Lem 4.4）。 -/
theorem plans_tight {X Y : Type*}
    [MetricSpace X] [MeasurableSpace X] [BorelSpace X] [CompleteSpace X] [TopologicalSpace.SeparableSpace X]
    [MetricSpace Y] [MeasurableSpace Y] [BorelSpace Y] [CompleteSpace Y] [TopologicalSpace.SeparableSpace Y]
    (A : Set (Measure X)) (B : Set (Measure Y)) (hA : A ⊆ Prob X) (hB : B ⊆ Prob Y)
    (hAt : IsTight A) (hBt : IsTight B) :
    IsTight (⋃ μ ∈ A, ⋃ ν ∈ B, Couplings μ ν) := by
  intro ε hε
  -- tex: A, B の tightness から compact 集合 K, L を ε/2 で選ぶ
  obtain ⟨K, hK, hKA⟩ := hAt (ε / 2) (by positivity)
  obtain ⟨L, hL, hLB⟩ := hBt (ε / 2) (by positivity)
  refine ⟨K ×ˢ L, hK.prod hL, ?_⟩
  -- tex: 任意の π ∈ Π(A,B) とその周辺分布 η ∈ A, ρ ∈ B
  intro π hπ
  simp only [mem_iUnion, exists_prop] at hπ
  obtain ⟨η, hη, ρ, hρ, -, hfst, hsnd⟩ := hπ
  -- tex: (x,y) が K×L の外にあるなら，x が K の外にあるか y が L の外にある
  have outside : univ \ K ×ˢ L ⊆ (univ \ K) ×ˢ univ ∪ univ ×ˢ (univ \ L) := by
    intro z hz
    simp only [Set.mem_sdiff, mem_univ, true_and, mem_prod, mem_union] at hz ⊢
    tauto
  have estimate : π (univ \ K ×ˢ L) ≤ π ((univ \ K) ×ˢ univ) + π (univ ×ˢ (univ \ L)) ∧
      π ((univ \ K) ×ˢ univ) + π (univ ×ˢ (univ \ L)) = η (univ \ K) + ρ (univ \ L) ∧
      η (univ \ K) + ρ (univ \ L) ≤ ENNReal.ofReal (ε / 2) + ENNReal.ofReal (ε / 2) ∧
      ENNReal.ofReal (ε / 2) + ENNReal.ofReal (ε / 2) = ENNReal.ofReal ε :=
    ⟨(measure_mono outside).trans (measure_union_le _ _),
      by rw [hfst _ (MeasurableSet.univ.diff hK.isClosed.measurableSet),
        hsnd _ (MeasurableSet.univ.diff hL.isClosed.measurableSet)],
      add_le_add (hKA η hη) (hLB ρ hρ),
      by rw [← ENNReal.ofReal_add (by positivity) (by positivity), add_halves]⟩
  exact estimate.1.trans (estimate.2.1.le.trans (estimate.2.2.1.trans estimate.2.2.2.le))

/-- **[tex: thm:wp-optimal-coupling-existence]** `W_p` の最適 coupling の存在（Villani Thm 4.1）。 -/
theorem optimal_coupling_exists {X : Type*}
    [MetricSpace X] [MeasurableSpace X] [BorelSpace X] [CompleteSpace X] [TopologicalSpace.SeparableSpace X]
    {p : ℝ} (hp : 1 ≤ p) (x₀ : X) {μ ν : Measure X} (hμ : μ ∈ Pp p x₀) (hν : ν ∈ Pp p x₀) :
    ∃ πstar ∈ Couplings μ ν, Wp p μ ν = cost p πstar ^ (1 / p) := by
  have := hμ.1
  have := hν.1
  have h1p : 0 < 1 / p := by have : 0 < p := by linarith
                             positivity
  -- 輸送コスト J(π) = cost p π の下限 I
  obtain ⟨I, hI⟩ : ∃ I, I = ⨅ π ∈ Couplings μ ν, cost p π := ⟨_, rfl⟩
  -- t ↦ t^{1/p} は連続かつ単調増加なので W_p = I^{1/p}
  have hWI : Wp p μ ν = I ^ (1 / p) := by
    unfold Wp
    rw [hI, ENNReal.iInf_rpow_of_pos h1p]
    refine iInf_congr fun π => ?_
    rw [ENNReal.iInf_rpow_of_pos h1p]
  -- 補題 lem:wp-finite より I < ∞
  have hItop : I < ∞ := by
    have := Wp_lt_top hp x₀ hμ hν
    rwa [hWI, ENNReal.rpow_lt_top_iff_of_pos h1p] at this
  -- 1. コストを下限に近づける：I ≤ J(π_k) < I + 1/(k+1)
  have hk : ∀ k : ℕ, ∃ π ∈ Couplings μ ν, cost p π < I + ((k + 1 : ℕ) : ℝ≥0∞)⁻¹ := by
    intro k
    have hlt : I < I + ((k + 1 : ℕ) : ℝ≥0∞)⁻¹ :=
      ENNReal.lt_add_right hItop.ne (ENNReal.inv_ne_zero.2 (ENNReal.natCast_ne_top _))
    conv_lhs at hlt => rw [hI]
    obtain ⟨π, hπ'⟩ := iInf_lt_iff.1 hlt
    obtain ⟨hπ, h⟩ := iInf_lt_iff.1 hπ'
    exact ⟨π, hπ, h⟩
  choose πs hπs hJ using hk
  have hIle : ∀ π ∈ Couplings μ ν, I ≤ cost p π := fun π hπ => by
    rw [hI]; exact iInf₂_le π hπ
  -- J(π_k) → I
  have hJlim : Tendsto (fun k => cost p (πs k)) atTop (𝓝 I) := by
    have hup : Tendsto (fun k : ℕ => I + ((k + 1 : ℕ) : ℝ≥0∞)⁻¹) atTop (𝓝 I) := by
      simpa using tendsto_const_nhds.add
        (ENNReal.tendsto_inv_nat_nhds_zero.comp (tendsto_add_atTop_nat 1))
    exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hup
      (fun k => hIle _ (hπs k)) (fun k => (hJ k).le)
  -- 2. 収束する部分列を取る
  -- {μ} の列は定数列なので，Prokhorov の定理より {μ} は tight
  have hsingle : ∀ η₀ : Measure X, IsProbabilityMeasure η₀ → IsTight ({η₀} : Set (Measure X)) := by
    intro η₀ hη₀
    refine (prokhorov {η₀} (singleton_subset_iff.2 hη₀)).1 ?_
    intro η hη
    have hηc : ∀ k, η k = η₀ := hη
    refine ⟨id, strictMono_id, η₀, hη₀, fun f _ => ?_⟩
    simp only [id, hηc]
    exact tendsto_const_nhds
  -- 補題 lem:wp-plans-tight から Π(μ,ν) は tight
  have htight := plans_tight {μ} {ν} (singleton_subset_iff.2 hμ.1) (singleton_subset_iff.2 hν.1)
    (hsingle μ hμ.1) (hsingle ν hν.1)
  have hF : (⋃ μ' ∈ ({μ} : Set (Measure X)), ⋃ ν' ∈ ({ν} : Set (Measure X)),
      Couplings μ' ν') ⊆ Prob (X × X) := by
    intro π hπ
    simp only [mem_iUnion, mem_singleton_iff, exists_prop, exists_eq_left] at hπ
    exact hπ.1
  have hmem : ∀ k, πs k ∈ ⋃ μ' ∈ ({μ} : Set (Measure X)), ⋃ ν' ∈ ({ν} : Set (Measure X)),
      Couplings μ' ν' := fun k => by
    simp only [mem_iUnion, mem_singleton_iff, exists_prop, exists_eq_left]
    exact hπs k
  -- 𝒳×𝒳 は Polish 空間なので，再び Prokhorov の定理により π_{k_j} ⇀ π*
  obtain ⟨φ, hφ, πstar, hπstar, hwc⟩ := (prokhorov _ hF).2 htight πs hmem
  have : IsProbabilityMeasure πstar := hπstar
  -- 3. 極限でも送り元と送り先の分布は変わらない
  -- 有界連続関数は有限測度について可積分
  have hint : ∀ (ρ : Measure X), IsFiniteMeasure ρ → ∀ f ∈ Cb X, Integrable f ρ :=
    fun ρ _ f hf => Integrable.of_bound hf.1.aestronglyMeasurable hf.2.choose
      (Eventually.of_forall fun x => by rw [Real.norm_eq_abs]; exact hf.2.choose_spec x)
  -- 第1周辺分布 μ*(A) := π*(A × 𝒳)
  have hfst : ∀ A : Set X, MeasurableSet A → πstar (A ×ˢ univ) = μ A := by
    obtain ⟨hmap, hprob⟩ := pushforward_spec (measurable_fst : Measurable (Prod.fst : X × X → X))
      πstar
    have := hprob hπstar
    have hμs : ∀ A, MeasurableSet A → πstar (A ×ˢ univ) = Measure.map Prod.fst πstar A :=
      fun A hA => by rw [hmap A hA, prod_univ]
    -- 有界連続関数による測度の判定で μ* = μ
    have heq : Measure.map Prod.fst πstar = μ := by
      apply eq_of_integral_Cb
      intro f hf
      -- (x,y) ↦ f(x) も有界連続
      have hCb2 : (fun z : X × X => f z.1) ∈ Cb (X × X) :=
        ⟨hf.1.comp continuous_fst, hf.2.choose, fun z => hf.2.choose_spec z.1⟩
      -- 周辺積分公式を π* と π_{k_j} に用いる
      have h1 : ∫ x, f x ∂(Measure.map Prod.fst πstar) = ∫ z, f z.1 ∂πstar :=
        ((marginal_integral_fst πstar _ hμs).2 f hf.1.measurable (hint _ inferInstance f hf)).symm
      have h2 : ∀ j, ∫ z, f z.1 ∂(πs (φ j)) = ∫ x, f x ∂μ := fun j => by
        have := (hπs (φ j)).1
        exact (marginal_integral_fst (πs (φ j)) μ (hπs (φ j)).2.1).2 f hf.1.measurable
          (hint _ inferInstance f hf)
      -- 弱収束から極限が一致する
      have hlim := hwc _ hCb2
      simp only [h2] at hlim
      rw [h1]
      exact (tendsto_nhds_unique tendsto_const_nhds hlim).symm
    intro A hA
    rw [hμs A hA, heq]
  -- y だけの関数で同様に調べれば，第2周辺分布は ν
  have hsnd : ∀ B : Set X, MeasurableSet B → πstar (univ ×ˢ B) = ν B := by
    obtain ⟨hmap, hprob⟩ := pushforward_spec (measurable_snd : Measurable (Prod.snd : X × X → X))
      πstar
    have := hprob hπstar
    have hνs : ∀ B, MeasurableSet B → πstar (univ ×ˢ B) = Measure.map Prod.snd πstar B :=
      fun B hB => by rw [hmap B hB, univ_prod]
    have heq : Measure.map Prod.snd πstar = ν := by
      apply eq_of_integral_Cb
      intro f hf
      have hCb2 : (fun z : X × X => f z.2) ∈ Cb (X × X) :=
        ⟨hf.1.comp continuous_snd, hf.2.choose, fun z => hf.2.choose_spec z.2⟩
      have h1 : ∫ y, f y ∂(Measure.map Prod.snd πstar) = ∫ z, f z.2 ∂πstar :=
        ((marginal_integral_snd πstar _ hνs).2 f hf.1.measurable (hint _ inferInstance f hf)).symm
      have h2 : ∀ j, ∫ z, f z.2 ∂(πs (φ j)) = ∫ y, f y ∂ν := fun j => by
        have := (hπs (φ j)).1
        exact (marginal_integral_snd (πs (φ j)) ν (hπs (φ j)).2.2).2 f hf.1.measurable
          (hint _ inferInstance f hf)
      have hlim := hwc _ hCb2
      simp only [h2] at hlim
      rw [h1]
      exact (tendsto_nhds_unique tendsto_const_nhds hlim).symm
    intro B hB
    rw [hνs B hB, heq]
  have hcpl : πstar ∈ Couplings μ ν := ⟨hπstar, hfst, hsnd⟩
  -- 4. 極限のコストが下限に一致する：I ≤ J(π*) ≤ liminf J(π_{k_j}) = I
  have hle : cost p πstar ≤ I :=
    calc cost p πstar ≤ liminf (fun j => cost p (πs (φ j))) atTop :=
          cost_lsc hp _ πstar (fun j => (hπs (φ j)).1) hwc
      _ = I := (hJlim.comp hφ.tendsto_atTop).liminf_eq
  refine ⟨πstar, hcpl, ?_⟩
  rw [hWI, le_antisymm hle (hIle πstar hcpl)]

end Wasserstein
