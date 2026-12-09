import Wasserstein.Ch3.Disintegration

/-!
# 第2章 §Wasserstein 距離の距離性（tex: `main/01_wasserstein_metrics.tex`）

接着補題は第3章の測度分解定理を用いるので，Lean ではこのファイルを第3章の後に置く。

**[tex: rem:wp-metric-references]** は文献との対応の注意のみ（形式化の対象なし）。
-/

open MeasureTheory Set Filter Topology
open scoped ENNReal NNReal

namespace Wasserstein

/-- **[tex: lem:wp-gluing]** 接着補題（Villani (2009) pp. 11–12）。 -/
theorem gluing {X Y Z : Type*}
    [MetricSpace X] [MeasurableSpace X] [BorelSpace X] [CompleteSpace X] [TopologicalSpace.SeparableSpace X]
    [MetricSpace Y] [MeasurableSpace Y] [BorelSpace Y] [CompleteSpace Y] [TopologicalSpace.SeparableSpace Y]
    [MetricSpace Z] [MeasurableSpace Z] [BorelSpace Z] [CompleteSpace Z] [TopologicalSpace.SeparableSpace Z]
    (μ : Measure X) (ν : Measure Y) (ξ : Measure Z)
    [IsProbabilityMeasure μ] [IsProbabilityMeasure ν] [IsProbabilityMeasure ξ]
    (π : Measure (X × Y)) (σ : Measure (Y × Z)) (hπ : π ∈ Couplings μ ν) (hσ : σ ∈ Couplings ν ξ) :
    ∃ γ : Measure (X × Y × Z), IsProbabilityMeasure γ ∧
      ∀ A B C, MeasurableSet A → MeasurableSet B → MeasurableSet C →
        γ (A ×ˢ B ×ˢ (univ : Set Z)) = π (A ×ˢ B) ∧
        γ ((univ : Set X) ×ˢ B ×ˢ C) = σ (B ×ˢ C) := by
  have : IsProbabilityMeasure σ := hσ.1
  have : IsProbabilityMeasure π := hπ.1
  -- tex: π ∈ Π(μ,ν) より π(𝒳 × B) = ν(B)
  have marginal_π : ∀ B, MeasurableSet B → π (univ ×ˢ B) = ν B := hπ.2.2
  -- tex: σ の写像 (y,z) ↦ (z,y) による像測度 σ'
  let S : Y × Z → Z × Y := fun w => (w.2, w.1)
  have S_measurable : Measurable S := measurable_snd.prodMk measurable_fst
  let σ' : Measure (Z × Y) := Measure.map S σ
  have : IsProbabilityMeasure σ' := (pushforward_spec S_measurable σ).2 hσ.1
  have rect_σ' : ∀ C B, MeasurableSet C → MeasurableSet B → σ' (C ×ˢ B) = σ (B ×ˢ C) := by
    intro C B hC hB
    rw [Measure.map_apply S_measurable (hC.prod hB)]
    congr 1
    ext w; simp [S, and_comm]
  have marginal_σ' : ∀ B, MeasurableSet B → σ' (univ ×ˢ B) = ν B := by
    intro B hB
    rw [rect_σ' _ _ MeasurableSet.univ hB, hσ.2.1 B hB]
  -- tex: 測度分解定理を π と σ' に適用する（第2周辺分布はどちらも ν）
  obtain ⟨⟨lam, hlam, hlamm, disint_π⟩, -⟩ := disintegration π ν (fun B hB => (marginal_π B hB).symm)
  obtain ⟨⟨sig, hsig, hsigm, disint_σ'⟩, -⟩ := disintegration σ' ν (fun B hB => (marginal_σ' B hB).symm)
  have disint_σ : ∀ B C, MeasurableSet B → MeasurableSet C → σ (B ×ˢ C) = ∫⁻ y in B, sig y C ∂ν :=
    fun B C hB hC => by rw [← rect_σ' C B hC hB, disint_σ' C B hC hB]
  -- tex: γ(A × B × C) = ∫_B λ_y(A) σ_y(C) dν(y)（定理 kernel-composition）
  obtain ⟨γ, ⟨hγ, compose⟩, -⟩ := kernel_composition ν lam sig hlam hsig hlamm hsigm
  -- tex: σ_y(𝒵) = 1 より
  have glue_left : ∀ A B, MeasurableSet A → MeasurableSet B →
      γ (A ×ˢ B ×ˢ (univ : Set Z)) = ∫⁻ y in B, lam y A ∂ν ∧ ∫⁻ y in B, lam y A ∂ν = π (A ×ˢ B) := by
    intro A B hA hB
    refine ⟨?_, (disint_π A B hA hB).symm⟩
    rw [compose A B univ hA hB MeasurableSet.univ]
    refine setLIntegral_congr_fun hB (fun y _ => ?_)
    simp [measure_univ]
  -- tex: λ_y(𝒳) = 1 より
  have glue_right : ∀ B C, MeasurableSet B → MeasurableSet C →
      γ ((univ : Set X) ×ˢ B ×ˢ C) = ∫⁻ y in B, sig y C ∂ν ∧ ∫⁻ y in B, sig y C ∂ν = σ (B ×ˢ C) := by
    intro B C hB hC
    refine ⟨?_, (disint_σ B C hB hC).symm⟩
    rw [compose univ B C MeasurableSet.univ hB hC]
    refine setLIntegral_congr_fun hB (fun y _ => ?_)
    simp [measure_univ]
  exact ⟨γ, hγ, fun A B C hA hB hC =>
    ⟨(glue_left A B hA hB).1.trans (glue_left A B hA hB).2,
      (glue_right B C hB hC).1.trans (glue_right B C hB hC).2⟩⟩

variable {X : Type*} [MetricSpace X] [MeasurableSpace X] [BorelSpace X] [CompleteSpace X]
  [TopologicalSpace.SeparableSpace X]

/-- 対角集合 `Δ = {(x,x)} = {z ∣ d(z.1,z.2) = 0}` は（`d` の連続性により）閉集合，特に Borel 集合。 -/
private lemma diag_measurableSet : MeasurableSet {z : X × X | ∃ x, z = (x, x)} := by
  have h : {z : X × X | ∃ x, z = (x, x)} = (fun z : X × X => dist z.1 z.2) ⁻¹' Iic 0 := by
    ext z
    simp only [mem_ofPred_eq, mem_preimage, mem_Iic, dist_le_zero]
    constructor
    · rintro ⟨x, rfl⟩; rfl
    · intro h; exact ⟨z.1, Prod.ext rfl h.symm⟩
  rw [h]
  exact (dist_spec (X := X)).2.2 measurableSet_Iic

/-- 被積分関数 `d(x,y)^p` の可測性。 -/
private lemma cost_integrand_measurable (p : ℝ) :
    Measurable (fun z : X × X => ENNReal.ofReal (dist z.1 z.2 ^ p)) :=
  ((dist_spec (X := X)).2.2.pow_const p).ennreal_ofReal

/-- **[tex: prop:wp-diagonal-coupling]** 対角集合に集中する coupling。 -/
theorem diagonal_coupling (μ : Measure X) [IsProbabilityMeasure μ] :
    ∃ π ∈ Couplings μ μ, π {z : X × X | ∃ x, z = (x, x)} = 1 := by
  -- tex: d は連続なので Δ は閉集合，特に Borel 集合
  have diag_measurable : MeasurableSet {z : X × X | ∃ x, z = (x, x)} := diag_measurableSet
  -- tex: π := μ ∘ T⁻¹，T(x) := (x,x)
  let T : X → X × X := fun x => (x, x)
  have T_measurable : Measurable T := measurable_id.prodMk measurable_id
  have prob : IsProbabilityMeasure (Measure.map T μ) := (pushforward_spec T_measurable μ).2 inferInstance
  -- tex: π(A × B) = μ(A ∩ B)
  have rect : ∀ A B : Set X, MeasurableSet A → MeasurableSet B →
      Measure.map T μ (A ×ˢ B) = μ (A ∩ B) := by
    intro A B hA hB
    rw [Measure.map_apply T_measurable (hA.prod hB)]
    rfl
  have marginal_fst : ∀ A : Set X, MeasurableSet A → Measure.map T μ (A ×ˢ univ) = μ A := by
    intro A hA; rw [rect A univ hA MeasurableSet.univ, inter_univ]
  have marginal_snd : ∀ B : Set X, MeasurableSet B → Measure.map T μ (univ ×ˢ B) = μ B := by
    intro B hB; rw [rect univ B MeasurableSet.univ hB, univ_inter]
  -- tex: π(Δ) = μ({x ∣ (x,x) ∈ Δ}) = μ(𝒳) = 1
  have preimage_diag : T ⁻¹' {z : X × X | ∃ x, z = (x, x)} = univ := by
    ext a; simp only [mem_preimage, mem_ofPred_eq, mem_univ, iff_true]; exact ⟨a, rfl⟩
  have diag_full : Measure.map T μ {z : X × X | ∃ x, z = (x, x)} = μ (T ⁻¹' {z : X × X | ∃ x, z = (x, x)}) ∧
      μ (T ⁻¹' {z : X × X | ∃ x, z = (x, x)}) = μ univ ∧ μ univ = 1 :=
    ⟨Measure.map_apply T_measurable diag_measurable, by rw [preimage_diag], measure_univ⟩
  exact ⟨Measure.map T μ, ⟨prob, marginal_fst, marginal_snd⟩,
    diag_full.1.trans (diag_full.2.1.trans diag_full.2.2)⟩

/-- 2（⇐）：`μ = ν` のとき，対角 coupling により `W_p(μ,μ) = 0`。 -/
theorem Wp_self_eq_zero {p : ℝ} (hp : 1 ≤ p) (μ : Measure X) [IsProbabilityMeasure μ] :
    Wp p μ μ = 0 := by
  have _hp0 : 0 < p := lt_of_lt_of_le one_pos hp
  -- tex: 対角集合で測度 1 の coupling（命題 wp-diagonal-coupling）
  obtain ⟨π, hπ, diag_one⟩ := diagonal_coupling μ
  have : IsProbabilityMeasure π := hπ.1
  -- tex: π は Δ の外に質量をもたない
  have off_diag : π {z : X × X | ∃ x, z = (x, x)}ᶜ = 0 :=
    (prob_compl_eq_zero_iff diag_measurableSet).2 diag_one
  have ae_diag : ∀ᵐ z ∂π, z ∈ {z : X × X | ∃ x, z = (x, x)} := mem_ae_iff.2 off_diag
  -- tex: Δ 上では d(x,x) = 0 なので輸送コストは 0
  have cost_zero : cost p π = 0 := by
    unfold cost
    rw [← lintegral_zero (μ := π)]
    refine lintegral_congr_ae (ae_diag.mono fun z hz => ?_)
    obtain ⟨x, rfl⟩ := hz
    simp [Real.zero_rpow _hp0.ne']
  have bound : Wp p μ μ ≤ cost p π ^ (1 / p) ∧ cost p π ^ (1 / p) = 0 :=
    ⟨iInf₂_le π hπ, by rw [cost_zero, ENNReal.zero_rpow_of_pos (by positivity)]⟩
  exact le_antisymm (bound.1.trans bound.2.le) bot_le

/-- 2（⇒）：`W_p(μ,ν) = 0` ならば `μ = ν`。 -/
theorem eq_of_Wp_eq_zero {p : ℝ} (hp : 1 ≤ p) (x₀ : X) {μ ν : Measure X}
    (hμ : μ ∈ Pp p x₀) (hν : ν ∈ Pp p x₀) (h : Wp p μ ν = 0) : μ = ν := by
  have _hp0 : 0 < p := lt_of_lt_of_le one_pos hp
  -- tex: 最適 coupling π* を取る
  obtain ⟨π, hπ, hπopt⟩ := optimal_coupling_exists hp x₀ hμ hν
  have cost_zero : cost p π = 0 := by
    rw [h] at hπopt
    rcases (ENNReal.rpow_eq_zero_iff.1 hπopt.symm) with h1 | h1
    · exact h1.1
    · exact absurd h1.2 (not_lt.2 (by positivity))
  -- tex: 被積分関数は非負なので d(x,y) = 0，すなわち x = y が π*-a.e.
  have ae_eq : ∀ᵐ z ∂π, z.1 = z.2 := by
    have h0 := (lintegral_eq_zero_iff (cost_integrand_measurable p)).1 cost_zero
    refine h0.mono fun z hz => ?_
    simp only [Pi.zero_apply, ENNReal.ofReal_eq_zero] at hz
    have hd : dist z.1 z.2 ^ p = 0 :=
      le_antisymm hz (Real.rpow_nonneg dist_nonneg _)
    exact dist_eq_zero.1 ((Real.rpow_eq_zero_iff_of_nonneg dist_nonneg).1 hd).1
  ext A hA
  -- tex: A × (𝒳 ∖ A) と (𝒳 ∖ A) × A は Δ と交わらない
  have _h1 : (A ×ˢ (univ : Set X) : Set (X × X)) =ᵐ[π] (A ×ˢ A : Set (X × X)) :=
    Filter.eventuallyEqSet_iff.2 (ae_eq.mono fun z hz => by
      simp only [mem_prod, mem_univ, and_true]; rw [← hz]; simp)
  have _h2 : ((univ : Set X) ×ˢ A : Set (X × X)) =ᵐ[π] (A ×ˢ A : Set (X × X)) :=
    Filter.eventuallyEqSet_iff.2 (ae_eq.mono fun z hz => by
      simp only [mem_prod, mem_univ, true_and]; rw [← hz]; simp)
  -- tex: 周辺分布の条件と有限加法性
  have chain_μ : μ A = π (A ×ˢ univ) ∧ π (A ×ˢ univ) = π (A ×ˢ A) :=
    ⟨(hπ.2.1 A hA).symm, measure_congr _h1⟩
  have chain_ν : ν A = π (univ ×ˢ A) ∧ π (univ ×ˢ A) = π (A ×ˢ A) :=
    ⟨(hπ.2.2 A hA).symm, measure_congr _h2⟩
  rw [chain_μ.1, chain_μ.2, chain_ν.1, chain_ν.2]

/-- 3：`π ↦ π ∘ S⁻¹`（`S(x,y) := (y,x)`）は `Π(μ,ν)` から `Π(ν,μ)` への写像。 -/
private lemma swap_mem_couplings {μ ν : Measure X} {π : Measure (X × X)} (hπ : π ∈ Couplings μ ν) :
    Measure.map Prod.swap π ∈ Couplings ν μ := by
  refine ⟨(pushforward_spec measurable_swap π).2 hπ.1, fun A hA => ?_, fun B hB => ?_⟩
  · rw [Measure.map_apply measurable_swap (hA.prod MeasurableSet.univ), preimage_swap_prod,
      hπ.2.2 A hA]
  · rw [Measure.map_apply measurable_swap (MeasurableSet.univ.prod hB), preimage_swap_prod,
      hπ.2.1 B hB]

/-- 3：変数変換公式と `d` の対称性より `∫ d^p dπ^⊤ = ∫ d^p dπ`。 -/
private lemma cost_swap (p : ℝ) (π : Measure (X × X)) :
    cost p (Measure.map Prod.swap π) = cost p π := by
  unfold cost
  rw [(change_of_variables measurable_swap π).1 _ (cost_integrand_measurable p)]
  simp only [Prod.fst_swap, Prod.snd_swap, dist_comm]

/-- 3：`W_p(ν,μ) ≤ W_p(μ,ν)`。 -/
theorem Wp_symm_le (p : ℝ) (μ ν : Measure X) : Wp p ν μ ≤ Wp p μ ν := by
  -- tex: S(x,y) := (y,x)，π^⊤ := π ∘ S⁻¹
  let S : X × X → X × X := fun w => (w.2, w.1)
  refine le_iInf₂ fun π hπ => ?_
  have transpose_coupling : Measure.map S π ∈ Couplings ν μ := swap_mem_couplings hπ
  -- tex: 変数変換公式と d の対称性
  have transpose_cost : cost p (Measure.map S π) = cost p π := cost_swap p π
  have bound : Wp p ν μ ≤ cost p (Measure.map S π) ^ (1 / p) ∧
      cost p (Measure.map S π) ^ (1 / p) = cost p π ^ (1 / p) :=
    ⟨iInf₂_le _ transpose_coupling, by rw [transpose_cost]⟩
  exact bound.1.trans bound.2.le

/-- `W_p(μ,ν) = (∫ d^p dπ)^{1/p} < ∞` ならば `∫ d^p dπ < ∞`。 -/
private lemma cost_lt_top_of_rpow {p : ℝ} (hp : 1 ≤ p) {c w : ℝ≥0∞} (hw : w < ∞)
    (h : w = c ^ (1 / p)) : c < ∞ := by
  have hp0 : 0 < p := lt_of_lt_of_le one_pos hp
  rw [lt_top_iff_ne_top]
  intro hc
  rw [hc, ENNReal.top_rpow_of_pos (by positivity)] at h
  exact hw.ne h

/-- 4：三角不等式 `W_p(μ,ξ) ≤ W_p(μ,ν) + W_p(ν,ξ)`（`[0,∞]` で）。 -/
theorem Wp_triangle {p : ℝ} (hp : 1 ≤ p) (x₀ : X) {μ ν ξ : Measure X}
    (hμ : μ ∈ Pp p x₀) (hν : ν ∈ Pp p x₀) (hξ : ξ ∈ Pp p x₀) :
    Wp p μ ξ ≤ Wp p μ ν + Wp p ν ξ := by
  have _hp0 : 0 < p := lt_of_lt_of_le one_pos hp
  have : IsProbabilityMeasure μ := hμ.1
  have : IsProbabilityMeasure ν := hν.1
  have : IsProbabilityMeasure ξ := hξ.1
  -- 最適 coupling `π ∈ Π(μ,ν)`，`σ ∈ Π(ν,ξ)`
  obtain ⟨π, hπ, hπopt⟩ := optimal_coupling_exists hp x₀ hμ hν
  obtain ⟨σ, hσ, hσopt⟩ := optimal_coupling_exists hp x₀ hν hξ
  have : IsProbabilityMeasure π := hπ.1
  have : IsProbabilityMeasure σ := hσ.1
  -- 接着補題
  obtain ⟨γ, hγ, hγm⟩ := gluing μ ν ξ π σ hπ hσ
  -- `ρ(E) := γ({(x,y,z) ∣ (x,z) ∈ E})`
  let T₁₃ : X × X × X → X × X := fun w => (w.1, w.2.2)
  let T₁₂ : X × X × X → X × X := fun w => (w.1, w.2.1)
  let T₂₃ : X × X × X → X × X := fun w => (w.2.1, w.2.2)
  have _hm13 : Measurable T₁₃ := measurable_fst.prodMk (measurable_snd.comp measurable_snd)
  have _hm12 : Measurable T₁₂ := measurable_fst.prodMk (measurable_fst.comp measurable_snd)
  have _hm23 : Measurable T₂₃ :=
    (measurable_fst.comp measurable_snd).prodMk (measurable_snd.comp measurable_snd)
  let ρ : Measure (X × X) := Measure.map T₁₃ γ
  have hρc : ρ ∈ Couplings μ ξ := by
    refine ⟨(pushforward_spec _hm13 γ).2 hγ, fun A hA => ?_, fun C hC => ?_⟩
    · rw [Measure.map_apply _hm13 (hA.prod MeasurableSet.univ)]
      have : T₁₃ ⁻¹' (A ×ˢ univ) = A ×ˢ (univ : Set X) ×ˢ (univ : Set X) := by
        ext w; simp [T₁₃]
      rw [this, (hγm A univ univ hA MeasurableSet.univ MeasurableSet.univ).1, hπ.2.1 A hA]
    · rw [Measure.map_apply _hm13 (MeasurableSet.univ.prod hC)]
      have : T₁₃ ⁻¹' (univ ×ˢ C) = (univ : Set X) ×ˢ (univ : Set X) ×ˢ C := by
        ext w; simp [T₁₃]
      rw [this, (hγm univ univ C MeasurableSet.univ MeasurableSet.univ hC).2, hσ.2.2 C hC]
  -- 矩形集合の全体は `Borel(𝒳 × 𝒳)` を生成する π-系なので，一致定理より
  -- `γ ∘ T₁₂⁻¹ = π`，`γ ∘ T₂₃⁻¹ = σ`
  obtain ⟨_hb1, _hb2, _hbpi⟩ := borel_product (X := X) (Y := X)
  have : IsProbabilityMeasure (Measure.map T₁₂ γ) := (pushforward_spec _hm12 γ).2 hγ
  have : IsProbabilityMeasure (Measure.map T₂₃ γ) := (pushforward_spec _hm23 γ).2 hγ
  have h12 : Measure.map T₁₂ γ = π := by
    refine measure_eq_of_piSystem _ (_hb2.trans _hb1) _hbpi _ _ (by simp [measure_univ]) ?_
    rintro S ⟨A, B, hA, hB, rfl⟩
    rw [Measure.map_apply _hm12 (hA.prod hB)]
    have : T₁₂ ⁻¹' (A ×ˢ B) = A ×ˢ B ×ˢ (univ : Set X) := by ext w; simp [T₁₂]
    rw [this, (hγm A B univ hA hB MeasurableSet.univ).1]
  have h23 : Measure.map T₂₃ γ = σ := by
    refine measure_eq_of_piSystem _ (_hb2.trans _hb1) _hbpi _ _ (by simp [measure_univ]) ?_
    rintro S ⟨B, C, hB, hC, rfl⟩
    rw [Measure.map_apply _hm23 (hB.prod hC)]
    have : T₂₃ ⁻¹' (B ×ˢ C) = (univ : Set X) ×ˢ B ×ˢ C := by ext w; simp [T₂₃]
    rw [this, (hγm univ B C MeasurableSet.univ hB hC).2]
  -- 変数変換公式による書き換え
  have _hcv := fun (T : X × X × X → X × X) (hT : Measurable T) =>
    (change_of_variables hT γ).1 _ (cost_integrand_measurable p)
  have hcπ : cost p π = ∫⁻ w, ENNReal.ofReal (|dist w.1 w.2.1| ^ p) ∂γ := by
    rw [← h12]; unfold cost; rw [_hcv T₁₂ _hm12]; simp [T₁₂, abs_of_nonneg dist_nonneg]
  have hcσ : cost p σ = ∫⁻ w, ENNReal.ofReal (|dist w.2.1 w.2.2| ^ p) ∂γ := by
    rw [← h23]; unfold cost; rw [_hcv T₂₃ _hm23]; simp [T₂₃, abs_of_nonneg dist_nonneg]
  have hcρ : cost p ρ = ∫⁻ w, ENNReal.ofReal (dist w.1 w.2.2 ^ p) ∂γ := by
    unfold cost; rw [_hcv T₁₃ _hm13]
  -- 有限性（補題 wp-finite）：Minkowski の不等式の仮定
  have hfinπ : cost p π < ∞ := cost_lt_top_of_rpow hp (Wp_lt_top hp x₀ hμ hν) hπopt
  have hfinσ : cost p σ < ∞ := cost_lt_top_of_rpow hp (Wp_lt_top hp x₀ hν hξ) hσopt
  have _hdm := (dist_spec (X := X)).2.2
  have _hF : Measurable (fun w : X × X × X => dist w.1 w.2.1) := _hdm.comp _hm12
  have _hG : Measurable (fun w : X × X × X => dist w.2.1 w.2.2) := _hdm.comp _hm23
  have hmink : (∫⁻ w, ENNReal.ofReal (|dist w.1 w.2.1 + dist w.2.1 w.2.2| ^ p) ∂γ) ^ (1 / p) ≤
      (∫⁻ w, ENNReal.ofReal (|dist w.1 w.2.1| ^ p) ∂γ) ^ (1 / p) +
        (∫⁻ w, ENNReal.ofReal (|dist w.2.1 w.2.2| ^ p) ∂γ) ^ (1 / p) :=
    minkowski γ _hF _hG hp (hcπ ▸ hfinπ) (hcσ ▸ hfinσ)
  -- `d` の三角不等式
  have htri : cost p ρ ≤ ∫⁻ w, ENNReal.ofReal (|dist w.1 w.2.1 + dist w.2.1 w.2.2| ^ p) ∂γ := by
    rw [hcρ]
    refine lintegral_mono fun w => ENNReal.ofReal_le_ofReal ?_
    rw [abs_of_nonneg (add_nonneg dist_nonneg dist_nonneg)]
    exact Real.rpow_le_rpow dist_nonneg (dist_triangle _ _ _) _hp0.le
  have estimate : Wp p μ ξ ≤ cost p ρ ^ (1 / p) ∧
      cost p ρ ^ (1 / p) ≤ (∫⁻ w, ENNReal.ofReal (|dist w.1 w.2.1 + dist w.2.1 w.2.2| ^ p) ∂γ) ^ (1 / p) ∧
      (∫⁻ w, ENNReal.ofReal (|dist w.1 w.2.1 + dist w.2.1 w.2.2| ^ p) ∂γ) ^ (1 / p) ≤
        (∫⁻ w, ENNReal.ofReal (|dist w.1 w.2.1| ^ p) ∂γ) ^ (1 / p) +
          (∫⁻ w, ENNReal.ofReal (|dist w.2.1 w.2.2| ^ p) ∂γ) ^ (1 / p) ∧
      (∫⁻ w, ENNReal.ofReal (|dist w.1 w.2.1| ^ p) ∂γ) ^ (1 / p) +
          (∫⁻ w, ENNReal.ofReal (|dist w.2.1 w.2.2| ^ p) ∂γ) ^ (1 / p) = Wp p μ ν + Wp p ν ξ :=
    ⟨iInf₂_le ρ hρc, ENNReal.rpow_le_rpow htri (by positivity), hmink,
      by rw [hπopt, hσopt, hcπ, hcσ]⟩
  exact estimate.1.trans (estimate.2.1.trans (estimate.2.2.1.trans estimate.2.2.2.le))

/-- **[tex: prop:wp-metric]** Wasserstein 距離は `𝒫_p(𝒳)` 上の距離である（Villani Def 6.4）。
距離の公理（tex: def:meas-metric-space）の3条件に，値が `[0,∞)` に入ること（非負性と有限性）を加えて述べる。 -/
theorem W_isMetric {p : ℝ} (hp : 1 ≤ p) (x₀ : X) :
    ∀ μ ∈ Pp p x₀, ∀ ν ∈ Pp p x₀, ∀ ξ ∈ Pp p x₀,
      (0 ≤ W p μ ν ∧ Wp p μ ν < ∞) ∧
      (W p μ ν = 0 ↔ μ = ν) ∧
      W p μ ν = W p ν μ ∧
      W p μ ξ ≤ W p μ ν + W p ν ξ := by
  intro μ hμ ν hν ξ hξ
  have : IsProbabilityMeasure μ := hμ.1
  -- 1. 非負性と有限性（補題 wp-finite）
  have _hfin : ∀ {a b : Measure X}, a ∈ Pp p x₀ → b ∈ Pp p x₀ → Wp p a b ≠ ∞ :=
    fun ha hb => (Wp_lt_top hp x₀ ha hb).ne
  refine ⟨⟨ENNReal.toReal_nonneg, Wp_lt_top hp x₀ hμ hν⟩, ?_, ?_, ?_⟩
  · -- 2. 一致の公理
    unfold W
    rw [ENNReal.toReal_eq_zero_iff]
    constructor
    · rintro (h | h)
      · exact eq_of_Wp_eq_zero hp x₀ hμ hν h
      · exact absurd h (_hfin hμ hν)
    · rintro rfl
      exact Or.inl (Wp_self_eq_zero hp μ)
  · -- 3. 対称性
    unfold W
    rw [le_antisymm (Wp_symm_le p ν μ) (Wp_symm_le p μ ν)]
  · -- 4. 三角不等式
    unfold W
    rw [← ENNReal.toReal_add (_hfin hμ hν) (_hfin hν hξ)]
    exact ENNReal.toReal_mono (ENNReal.add_ne_top.2 ⟨_hfin hμ hν, _hfin hν hξ⟩)
      (Wp_triangle hp x₀ hμ hν hξ)

/-- **[tex: def:wp-wasserstein-space]** `p` 次の Wasserstein 空間 `(𝒫_p(𝒳), W_p)`。 -/
noncomputable def wassersteinSpace {p : ℝ} (hp : 1 ≤ p) (x₀ : X) : MetricSpace (Pp p x₀) where
  dist μ ν := W p μ.1 ν.1
  dist_self μ := ((W_isMetric hp x₀ μ.1 μ.2 μ.1 μ.2 μ.1 μ.2).2.1).2 rfl
  dist_comm μ ν := (W_isMetric hp x₀ μ.1 μ.2 ν.1 ν.2 ν.1 ν.2).2.2.1
  dist_triangle μ ν ξ := (W_isMetric hp x₀ μ.1 μ.2 ν.1 ν.2 ξ.1 ξ.2).2.2.2
  eq_of_dist_eq_zero {μ ν} h := Subtype.ext (((W_isMetric hp x₀ μ.1 μ.2 ν.1 ν.2 ν.1 ν.2).2.1).1 h)

/-- **[tex: def:wp-wasserstein-space]** `wassersteinSpace` の距離は `W_p` である。 -/
theorem wassersteinSpace_dist {p : ℝ} (hp : 1 ≤ p) (x₀ : X) (μ ν : Pp p x₀) :
    (wassersteinSpace hp x₀).dist μ ν = W p μ.1 ν.1 := by
  rfl

end Wasserstein
