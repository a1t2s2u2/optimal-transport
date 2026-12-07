import Wasserstein.Ch3.RMK

/-!
# 第3章 §測度分解定理（tex: `main/02_disintegration.tex`）
-/

open MeasureTheory Set Filter Topology
open scoped ENNReal NNReal

namespace Wasserstein

set_option linter.unusedSectionVars false

/-! ### 補題 dis-compact の証明のための準備 -/

section CompactCase

variable {K Y : Type*} [MetricSpace K] [CompactSpace K] [Nonempty K]
  [MeasurableSpace K] [BorelSpace K] [MetricSpace Y] [MeasurableSpace Y] [BorelSpace Y]

/-- 連続関数 `f ∈ C(K)` を第1成分で `K × 𝒴` 上の関数とみたものは，有限測度について可積分。 -/
private lemma integrable_comp_fst (ρ : Measure (K × Y)) [IsFiniteMeasure ρ] (f : C(K, ℝ)) :
    Integrable (fun z : K × Y => f z.1) ρ :=
  Integrable.of_bound (f.continuous.measurable.comp measurable_fst).aestronglyMeasurable ‖f‖
    (Filter.Eventually.of_forall fun z => f.norm_coe_le_norm z.1)

/-- 連続関数 `f ∈ C(K)` は `K` 上の有限測度について可積分。 -/
private lemma integrable_cont (μ : Measure K) [IsFiniteMeasure μ] (f : C(K, ℝ)) :
    Integrable (fun x => f x) μ :=
  Integrable.of_bound f.continuous.measurable.aestronglyMeasurable ‖f‖
    (Filter.Eventually.of_forall fun x => f.norm_coe_le_norm x)

/-- `ν(B) = π(K × B)`。 -/
private lemma map_snd_apply (π : Measure (K × Y)) {B : Set Y} (hB : MeasurableSet B) :
    Measure.map Prod.snd π B = π (univ ×ˢ B) := by
  rw [Measure.map_apply measurable_snd hB, univ_prod]

/-- 1：`f⁺ := max{f,0}` に対する `ν_{f⁺}(B) := ∫_{K×B} f⁺(x) dπ(x,y)`（`ENNReal.ofReal (f x) = f⁺(x)`）。
単調収束定理（`lintegral_iUnion`）により測度である。 -/
private noncomputable def nuPos (π : Measure (K × Y)) (f : C(K, ℝ)) : Measure Y :=
  Measure.ofMeasurable (fun B _ => ∫⁻ z in univ ×ˢ B, ENNReal.ofReal (f z.1) ∂π) (by simp)
    (by
      intro B hB hd
      rw [prod_iUnion]
      refine lintegral_iUnion (fun i => MeasurableSet.univ.prod (hB i)) ?_ _
      intro i j hij
      exact Set.disjoint_prod.2 (Or.inr (hd hij)))

private lemma nuPos_apply (π : Measure (K × Y)) (f : C(K, ℝ)) {B : Set Y} (hB : MeasurableSet B) :
    nuPos π f B = ∫⁻ z in univ ×ˢ B, ENNReal.ofReal (f z.1) ∂π := by
  rw [nuPos, Measure.ofMeasurable_apply _ hB]

/-- `ν_{f⁺}` は有限測度。 -/
private lemma nuPos_finite (π : Measure (K × Y)) [IsFiniteMeasure π] (f : C(K, ℝ)) :
    IsFiniteMeasure (nuPos π f) := by
  refine ⟨?_⟩
  rw [nuPos_apply π f MeasurableSet.univ]
  calc ∫⁻ z in univ ×ˢ univ, ENNReal.ofReal (f z.1) ∂π
      ≤ ∫⁻ _ in univ ×ˢ (univ : Set Y), ENNReal.ofReal ‖f‖ ∂π :=
        lintegral_mono fun z => ENNReal.ofReal_le_ofReal
          ((le_abs_self _).trans (f.norm_coe_le_norm z.1))
    _ < ∞ := by
        rw [lintegral_const]
        exact ENNReal.mul_lt_top ENNReal.ofReal_lt_top (measure_lt_top _ _)

end CompactCase

/-! #### 4. 線形汎関数 `m_y` の構成と `C(K)` 全体への拡張 -/

section Extension

variable {K : Type*} [MetricSpace K] [CompactSpace K]

/-- 4 の仮定：`D` は稠密で `1` を含み有理係数の線形結合で閉じ，`φ = m_y` は `D` 上で
(a) 有理係数の線形性，(b) `φ(1) = 1`，(c) `|φ(f)| ≤ ‖f‖` をみたす。 -/
private structure ExtHyp (D : Set C(K, ℝ)) (φ : C(K, ℝ) → ℝ) : Prop where
  dense : Dense D
  one_mem : (1 : C(K, ℝ)) ∈ D
  lin_mem : ∀ f ∈ D, ∀ g ∈ D, ∀ a b : ℚ, (a : ℝ) • f + (b : ℝ) • g ∈ D
  lin : ∀ f ∈ D, ∀ g ∈ D, ∀ a b : ℚ, φ ((a : ℝ) • f + (b : ℝ) • g) = a * φ f + b * φ g
  one : φ 1 = 1
  bound : ∀ f ∈ D, |φ f| ≤ ‖f‖

namespace ExtHyp

variable {D : Set C(K, ℝ)} {φ : C(K, ℝ) → ℝ}

/-- `f, g ∈ D` ならば `f - g ∈ D`。 -/
private lemma sub_mem (h : ExtHyp D φ) {f g : C(K, ℝ)} (hf : f ∈ D) (hg : g ∈ D) : f - g ∈ D := by
  have := h.lin_mem f hf g hg 1 (-1)
  simpa [sub_eq_add_neg] using this

/-- (3) と三角不等式：`|m_y(f) - m_y(g)| = |m_y(f - g)| ≤ ‖f - g‖`（`f, g ∈ D`）。 -/
private lemma lip (h : ExtHyp D φ) {f g : C(K, ℝ)} (hf : f ∈ D) (hg : g ∈ D) :
    |φ f - φ g| ≤ ‖f - g‖ := by
  have h1 := h.lin f hf g hg 1 (-1)
  have h2 := h.bound _ (h.sub_mem hf hg)
  have e : ((1 : ℚ) : ℝ) • f + ((-1 : ℚ) : ℝ) • g = f - g := by simp [sub_eq_add_neg]
  rw [e] at h1
  rw [h1] at h2
  simpa [sub_eq_add_neg] using h2

/-- `D` の元による近似列 `f_k`，`‖f_k - f‖ < 1/(k+1)`。 -/
private noncomputable def approx (h : ExtHyp D φ) (f : C(K, ℝ)) (k : ℕ) : C(K, ℝ) :=
  Classical.choose (h.dense.exists_dist_lt f (Nat.one_div_pos_of_nat (n := k)))

private lemma approx_mem (h : ExtHyp D φ) (f : C(K, ℝ)) (k : ℕ) : h.approx f k ∈ D :=
  (Classical.choose_spec (h.dense.exists_dist_lt f (Nat.one_div_pos_of_nat (n := k)))).1

private lemma approx_tendsto (h : ExtHyp D φ) (f : C(K, ℝ)) :
    Tendsto (h.approx f) atTop (𝓝 f) := by
  rw [tendsto_iff_dist_tendsto_zero]
  refine squeeze_zero (fun _ => dist_nonneg) (fun k => ?_) tendsto_one_div_add_atTop_nhds_zero_nat
  rw [dist_comm]
  exact (Classical.choose_spec (h.dense.exists_dist_lt f (Nat.one_div_pos_of_nat (n := k)))).2.le

/-- `D` の元の列 `g_k → f` に対し `(m_y(g_k))_k` は Cauchy 列。 -/
private lemma cauchy (h : ExtHyp D φ) {g : ℕ → C(K, ℝ)} (hgD : ∀ k, g k ∈ D) {f : C(K, ℝ)}
    (hg : Tendsto g atTop (𝓝 f)) : CauchySeq fun k => φ (g k) := by
  rw [Metric.cauchySeq_iff]
  intro ε hε
  obtain ⟨N, hN⟩ := Metric.cauchySeq_iff.1 hg.cauchySeq ε hε
  refine ⟨N, fun m hm n hn => ?_⟩
  rw [Real.dist_eq]
  exact (h.lip (hgD m) (hgD n)).trans_lt (by rw [← dist_eq_norm]; exact hN m hm n hn)

end ExtHyp

end Extension

/-! #### 3. 可算稠密集合と共通の零集合，5. Riesz–Markov–Kakutani による測度の構成 -/

section CompactCase2

variable {K Y : Type*} [MetricSpace K] [CompactSpace K] [Nonempty K]
  [MeasurableSpace K] [BorelSpace K] [MetricSpace Y] [MeasurableSpace Y] [BorelSpace Y]

/-- `{y ∣ u(y) ≠ v(y)}` は Borel 集合（`u, v` は Borel 可測）。 -/
private lemma measurableSet_ne_real {u v : Y → ℝ} (hu : Measurable u) (hv : Measurable v) :
    MeasurableSet {y | u y ≠ v y} := by
  have e : {y | u y ≠ v y} = (fun y => u y - v y) ⁻¹' (Iio 0 ∪ Ioi 0) := by
    ext y
    simp only [mem_ofPred_eq, mem_preimage, mem_union, mem_Iio, mem_Ioi, sub_neg, sub_pos]
    exact ne_iff_lt_or_gt
  rw [e]
  exact (hu.sub hv) (measurableSet_Iio.union measurableSet_Ioi)

/-- 3：例外集合の合併
`N := ⋃ N^{(a)}_{f,g,a,b} ∪ N^{(b)} ∪ ⋃ N^{(c)}_f`（`f, g ∈ D`，`a, b ∈ ℚ`）。 -/
private def NSet (l : C(K, ℝ) → Y → ℝ) (D : Set C(K, ℝ)) : Set Y :=
  (⋃ f ∈ D, ⋃ g ∈ D, ⋃ a : ℚ, ⋃ b : ℚ,
      {y | l ((a : ℝ) • f + (b : ℝ) • g) y ≠ a * l f y + b * l g y}) ∪
    {y | l 1 y ≠ 1} ∪ ⋃ f ∈ D, {y | ‖f‖ < |l f y|}

/-- 3：`N` は Borel 集合。 -/
private lemma NSet_measurable {l : C(K, ℝ) → Y → ℝ} (hl : ∀ f, Measurable (l f))
    {D : Set C(K, ℝ)} (hD : D.Countable) : MeasurableSet (NSet l D) := by
  refine ((MeasurableSet.biUnion hD fun f _ => MeasurableSet.biUnion hD fun g _ =>
    MeasurableSet.iUnion fun a => MeasurableSet.iUnion fun b =>
      measurableSet_ne_real (hl _)
        (((hl f).const_mul _).add ((hl g).const_mul _))).union
    (measurableSet_ne_real (hl _) measurable_const)).union
    (MeasurableSet.biUnion hD fun f _ => ?_)
  exact (continuous_abs.measurable.comp (hl f)) measurableSet_Ioi

/-- 3：`ν(N) = 0`（2 より各例外集合は `ν`-零集合）。 -/
private lemma NSet_null (ν : Measure Y) {l : C(K, ℝ) → Y → ℝ} {D : Set C(K, ℝ)}
    (hD : D.Countable)
    (ha : ∀ (f g : C(K, ℝ)) (a b : ℝ), l (a • f + b • g) =ᵐ[ν] fun y => a * l f y + b * l g y)
    (hb : l 1 =ᵐ[ν] fun _ => (1 : ℝ)) (hc : ∀ f : C(K, ℝ), ∀ᵐ y ∂ν, |l f y| ≤ ‖f‖) :
    ν (NSet l D) = 0 := by
  refine measure_union_null (measure_union_null ?_ ?_) ?_
  · refine (measure_biUnion_null_iff hD).2 fun f _ => (measure_biUnion_null_iff hD).2 fun g _ =>
      measure_iUnion_null fun a => measure_iUnion_null fun b => ?_
    exact ae_iff.1 (ha f g a b)
  · exact ae_iff.1 hb
  · refine (measure_biUnion_null_iff hD).2 fun f _ => ?_
    have := ae_iff.1 (hc f)
    simpa only [not_le] using this

end CompactCase2

/-! #### 6. 連続関数に対する可測性と積分公式，7. 閉集合と Borel 集合への拡張 -/

section CompactCase3

variable {K Y : Type*} [MetricSpace K] [CompactSpace K] [Nonempty K]
  [MeasurableSpace K] [BorelSpace K] [MetricSpace Y] [MeasurableSpace Y] [BorelSpace Y]

/-- `|a_k - b| ≤ e_k c`，`e_k → 0` ならば `a_k → b`。 -/
private lemma tendsto_of_abs_sub_le {a : ℕ → ℝ} {b c : ℝ} {e : ℕ → ℝ}
    (he : Tendsto e atTop (𝓝 0)) (h : ∀ k, |a k - b| ≤ e k * c) : Tendsto a atTop (𝓝 b) := by
  rw [tendsto_iff_dist_tendsto_zero]
  refine squeeze_zero (fun _ => dist_nonneg) (fun k => ?_) (by simpa using he.mul_const c)
  rw [Real.dist_eq]; exact h k

/-- 確率測度 `λ` について `|∫ f dλ| ≤ ‖f‖`。 -/
private lemma abs_integral_le (lam : Measure K) [IsProbabilityMeasure lam] (f : C(K, ℝ)) :
    |∫ x, f x ∂lam| ≤ ‖f‖ := by
  have := norm_integral_le_of_norm_le_const (μ := lam)
    (Filter.Eventually.of_forall fun x => f.norm_coe_le_norm x)
  simpa using this

end CompactCase3

/-! ### 定理 meas-disintegration の証明のための準備 -/

section General

variable {X Y : Type*}
  [MetricSpace X] [MeasurableSpace X] [BorelSpace X] [CompleteSpace X] [TopologicalSpace.SeparableSpace X]
  [MetricSpace Y] [MeasurableSpace Y] [BorelSpace Y] [CompleteSpace Y] [TopologicalSpace.SeparableSpace Y]


/-- **[tex: thm:meas-disintegration]** 証明の第1部：compact な場合の分解。
（`K × 𝒴` 上の測度は Mathlib の直積 σ-代数上の測度として書く。`K` は第2可算なので，
直積 σ-代数は `Borel(K × 𝒴)` と一致する。） -/
theorem disintegration_compact {K Y : Type*} [MetricSpace K] [CompactSpace K] [Nonempty K]
    [MeasurableSpace K] [BorelSpace K] [MetricSpace Y] [MeasurableSpace Y] [BorelSpace Y]
    (π : Measure (K × Y)) [IsFiniteMeasure π]
    (ν : Measure Y) (hν : ∀ B, MeasurableSet B → ν B = π (univ ×ˢ B)) :
    ∃ lam : Y → Measure K, (∀ y, IsProbabilityMeasure (lam y)) ∧
      (∀ A, MeasurableSet A → Measurable (fun y => lam y A)) ∧
      ∀ A B, MeasurableSet A → MeasurableSet B →
        π (A ×ˢ B) = ∫⁻ y in B, lam y A ∂ν := by
  classical
  -- tex: ν(B) = π(K × B) は第2成分への像測度に等しい
  have _hνeq : ν = Measure.map Prod.snd π := Measure.ext fun B hB => by
    rw [hν B hB, Measure.map_apply measurable_snd hB, univ_prod]
  have nu_finite : IsFiniteMeasure ν := by rw [_hνeq]; infer_instance
  /- 1. Radon–Nikodym の定理による l_f の構成 -/
  -- (1)：`|ν_f(B)| ≤ ‖f‖ ν(B)`
  have nu_bound : ∀ (f : C(K, ℝ)) B, MeasurableSet B →
      |∫ z in univ ×ˢ B, f z.1 ∂π| ≤ ‖f‖ * (ν B).toReal := by
    intro f B hB
    rw [hν B hB, ← Real.norm_eq_abs]
    exact norm_setIntegral_le_of_norm_le_const (measure_lt_top _ _)
      fun z _ => f.norm_coe_le_norm z.1
  -- 正部分 `g⁺` の積分の密度（`g⁺ = 0` なら零関数を選ぶ）
  have pos_density : ∀ g : C(K, ℝ), ∃ h : Y → ℝ, Measurable h ∧ (∀ y, 0 ≤ h y) ∧
      Integrable h ν ∧ (∀ B, MeasurableSet B →
        ∫ y in B, h y ∂ν = ∫ z in univ ×ˢ B, g⁺ z.1 ∂π) ∧ (g⁺ = 0 → h = 0) := by
    intro g
    have hpp : ∀ x, g⁺ x = max (g x) 0 := fun x => by simp [posPart_def]
    by_cases hg0 : g⁺ = 0
    · refine ⟨0, measurable_const, fun _ => le_rfl, integrable_zero _ _ _, fun B _ => ?_, fun _ => rfl⟩
      simp [hg0]
    have pos_le : ∀ B, MeasurableSet B →
        ∫ z in univ ×ˢ B, g⁺ z.1 ∂π ≤ ‖g‖ * (ν B).toReal := by
      intro B hB
      simp only [hpp]
      rw [hν B hB]
      refine (le_abs_self _).trans ?_
      rw [← Real.norm_eq_abs]
      exact norm_setIntegral_le_of_norm_le_const (measure_lt_top _ _) fun z _ => by
        rw [Real.norm_eq_abs, abs_of_nonneg (le_max_right _ _)]
        exact max_le ((le_abs_self _).trans (g.norm_coe_le_norm z.1)) (norm_nonneg g)
    -- `ν_{g⁺}(B) = ∫_{K×B} g⁺ dπ`
    have _hnu : ∀ B, MeasurableSet B →
        nuPos π g B = ENNReal.ofReal (∫ z in univ ×ˢ B, g⁺ z.1 ∂π) := by
      intro B hB
      simp only [hpp]
      rw [nuPos_apply π g hB, ofReal_integral_eq_lintegral_ofReal
        (integrable_comp_fst π g).pos_part.integrableOn
        (Filter.Eventually.of_forall fun z => le_max_right _ _)]
      refine lintegral_congr fun z => ?_
      rcases le_total (g z.1) 0 with h | h
      · rw [max_eq_right h, ENNReal.ofReal_of_nonpos h, ENNReal.ofReal_zero]
      · rw [max_eq_left h]
    have := nuPos_finite π g
    -- 評価から `ν(B) = 0` ならば `ν_{g⁺}(B) = 0`
    have _hac : AbsCont (nuPos π g) ν := fun B hB h0 => by
      rw [_hnu B hB]
      have h := pos_le B hB
      rw [h0, ENNReal.toReal_zero, mul_zero] at h
      exact ENNReal.ofReal_eq_zero.2 h
    obtain ⟨h, hh, hh0, hhi, hhB, -⟩ := radon_nikodym ν (nuPos π g) _hac
    refine ⟨h, hh, hh0, hhi, fun B hB => ?_, fun h' => absurd h' hg0⟩
    rw [integral_eq_lintegral_of_nonneg_ae (Filter.Eventually.of_forall hh0) hh.aestronglyMeasurable,
      ← hhB B hB, _hnu B hB, ENNReal.toReal_ofReal
        (setIntegral_nonneg (MeasurableSet.univ.prod hB) fun z _ => by
          rw [hpp]; exact le_max_right _ _)]
  choose lpos p_measurable _p_nonneg p_int p_formula _p_zero using pos_density
  let l : C(K, ℝ) → Y → ℝ := fun f y => lpos f⁺ y - lpos f⁻ y
  have l_measurable : ∀ f, Measurable (l f) := fun f => (p_measurable _).sub (p_measurable _)
  have l_int : ∀ f, Integrable (l f) ν := fun f => (p_int _).sub (p_int _)
  have l_formula : ∀ f B, MeasurableSet B →
      ∫ y in B, l f y ∂ν = ∫ z in univ ×ˢ B, f z.1 ∂π := by
    intro f B hB
    have chain : ∫ y in B, l f y ∂ν = ∫ y in B, lpos f⁺ y ∂ν - ∫ y in B, lpos f⁻ y ∂ν ∧
        ∫ y in B, lpos f⁺ y ∂ν - ∫ y in B, lpos f⁻ y ∂ν =
          ∫ z in univ ×ˢ B, f⁺ z.1 ∂π - ∫ z in univ ×ˢ B, f⁻ z.1 ∂π ∧
        ∫ z in univ ×ˢ B, f⁺ z.1 ∂π - ∫ z in univ ×ˢ B, f⁻ z.1 ∂π =
          ∫ z in univ ×ˢ B, f z.1 ∂π := by
      refine ⟨integral_sub (p_int _).integrableOn (p_int _).integrableOn, ?_, ?_⟩
      · rw [p_formula _ B hB, p_formula _ B hB, posPart_eq_self.2 (posPart_nonneg f),
          posPart_eq_self.2 (negPart_nonneg f)]
      · rw [← integral_sub (integrable_comp_fst π f⁺).integrableOn
          (integrable_comp_fst π f⁻).integrableOn]
        congr 1
        funext z
        rw [← ContinuousMap.sub_apply, posPart_sub_negPart]
    exact chain.1.trans (chain.2.1.trans chain.2.2)
  /- 2. f ↦ l_f の性質 -/
  have l_linear : ∀ (f g : C(K, ℝ)) (a b : ℝ),
      l (a • f + b • g) =ᵐ[ν] fun y => a * l f y + b * l g y := by
    intro f g a b
    have chain : ∀ B, MeasurableSet B →
        ∫ y in B, l (a • f + b • g) y ∂ν = ∫ z in univ ×ˢ B, (a • f + b • g) z.1 ∂π ∧
        ∫ z in univ ×ˢ B, (a • f + b • g) z.1 ∂π =
          a * ∫ z in univ ×ˢ B, f z.1 ∂π + b * ∫ z in univ ×ˢ B, g z.1 ∂π ∧
        a * ∫ z in univ ×ˢ B, f z.1 ∂π + b * ∫ z in univ ×ˢ B, g z.1 ∂π =
          a * ∫ y in B, l f y ∂ν + b * ∫ y in B, l g y ∂ν ∧
        a * ∫ y in B, l f y ∂ν + b * ∫ y in B, l g y ∂ν = ∫ y in B, (a * l f y + b * l g y) ∂ν := by
      intro B hB
      refine ⟨l_formula _ B hB, ?_, by rw [l_formula f B hB, l_formula g B hB], ?_⟩
      · rw [← integral_const_mul, ← integral_const_mul, ← integral_add
          ((integrable_comp_fst π f).integrableOn.const_mul a)
          ((integrable_comp_fst π g).integrableOn.const_mul b)]
        simp
      · rw [integral_add ((l_int f).const_mul a).integrableOn ((l_int g).const_mul b).integrableOn,
          integral_const_mul, integral_const_mul]
    exact ae_eq_of_setIntegral_eq ν _ _ (l_measurable _)
      (((l_measurable f).const_mul a).add ((l_measurable g).const_mul b)) (l_int _)
      (((l_int f).const_mul a).add ((l_int g).const_mul b)) fun B hB =>
        (chain B hB).1.trans ((chain B hB).2.1.trans ((chain B hB).2.2.1.trans (chain B hB).2.2.2))
  have l_one : l 1 =ᵐ[ν] fun _ => (1 : ℝ) := by
    have chain : ∀ B, MeasurableSet B →
        ∫ y in B, l 1 y ∂ν = ∫ z in univ ×ˢ B, (1 : C(K, ℝ)) z.1 ∂π ∧
        ∫ z in univ ×ˢ B, (1 : C(K, ℝ)) z.1 ∂π = (ν B).toReal ∧
        (ν B).toReal = ∫ y in B, (1 : ℝ) ∂ν := by
      intro B hB
      refine ⟨l_formula 1 B hB, ?_, ?_⟩
      · rw [hν B hB]
        simp [Measure.real, Measure.restrict_apply MeasurableSet.univ]
      · simp [Measure.real, Measure.restrict_apply MeasurableSet.univ]
    exact ae_eq_of_setIntegral_eq ν _ _ (l_measurable 1) measurable_const (l_int 1)
      (integrable_const _) fun B hB => (chain B hB).1.trans ((chain B hB).2.1.trans (chain B hB).2.2)
  have l_bound : ∀ f : C(K, ℝ), ∀ᵐ y ∂ν, |l f y| ≤ ‖f‖ := by
    intro f
    have set_bound : ∀ B, MeasurableSet B → |∫ y in B, l f y ∂ν| ≤ ‖f‖ * (ν B).toReal := by
      intro B hB
      rw [l_formula f B hB]
      exact nu_bound f B hB
    have upper : ∀ᵐ y ∂ν, l f y ≤ ‖f‖ :=
      pointwise_bound ν (l f) (l_measurable f) (l_int f) ‖f‖
        fun B hB => (le_abs_self _).trans (set_bound B hB)
    have lower : ∀ᵐ y ∂ν, -l f y ≤ ‖f‖ :=
      pointwise_bound ν (fun y => -l f y) (l_measurable f).neg (l_int f).neg ‖f‖
        fun B hB => by rw [integral_neg]; exact (neg_le_abs _).trans (set_bound B hB)
    filter_upwards [upper, lower] with y h1 h2
    exact abs_le.2 ⟨by linarith, h1⟩
  /- 3. 可算稠密集合と共通の零集合 -/
  have D_exists : ∃ D : Set C(K, ℝ), D.Countable ∧ Dense D ∧ (1 : C(K, ℝ)) ∈ D ∧
      ∀ f ∈ D, ∀ g ∈ D, ∀ a b : ℚ, (a : ℝ) • f + (b : ℝ) • g ∈ D := (ck_separable (K := K)).2
  obtain ⟨D, _hDc, _hDd, _hD1, _hDlin⟩ := D_exists
  let N : Set Y := (⋃ f ∈ D, ⋃ g ∈ D, ⋃ a : ℚ, ⋃ b : ℚ,
      {y | l ((a : ℝ) • f + (b : ℝ) • g) y ≠ a * l f y + b * l g y}) ∪
    {y | l 1 y ≠ 1} ∪ ⋃ f ∈ D, {y | ‖f‖ < |l f y|}
  have N_measurable : MeasurableSet N := NSet_measurable l_measurable _hDc
  have N_null : ν N = 0 := NSet_null ν _hDc l_linear l_one l_bound
  /- 4. 線形汎関数 m_y の構成と C(K) 全体への拡張 -/
  have m_ext : ∀ y, y ∉ N → ∃ m : C(K, ℝ) →ₗ[ℝ] ℝ, (∀ f : C(K, ℝ), (∀ x, 0 ≤ f x) → 0 ≤ m f) ∧
      m 1 = 1 ∧ ∀ f ∈ D, m f = l f y := by
    intro y hy
    -- `y ∉ N` では (a)–(c) が `D` 上で同時に成り立つ
    have ha : ∀ f ∈ D, ∀ g ∈ D, ∀ a b : ℚ,
        l ((a : ℝ) • f + (b : ℝ) • g) y = a * l f y + b * l g y := by
      intro f hf g hg a b
      by_contra hne
      exact hy (Or.inl (Or.inl (mem_biUnion hf (mem_biUnion hg
        (mem_iUnion.2 ⟨a, mem_iUnion.2 ⟨b, hne⟩⟩)))))
    have hb : l 1 y = 1 := by
      by_contra hne
      exact hy (Or.inl (Or.inr hne))
    have hc : ∀ f ∈ D, |l f y| ≤ ‖f‖ := by
      intro f hf
      by_contra hne
      exact hy (Or.inr (mem_biUnion hf (not_le.1 hne)))
    have hE : ExtHyp D (fun f => l f y) := ⟨_hDd, _hD1, _hDlin, ha, hb, hc⟩
    have lip : ∀ f ∈ D, ∀ g ∈ D, |l f y - l g y| ≤ ‖f - g‖ := fun f hf g hg => hE.lip hf hg
    -- `D` の元による一様近似
    have approx : ∀ f : C(K, ℝ), ∃ s : ℕ → C(K, ℝ), (∀ n, s n ∈ D) ∧
        Tendsto (fun n => ‖s n - f‖) atTop (𝓝 0) := fun f =>
      ⟨hE.approx f, hE.approx_mem f, tendsto_iff_norm_sub_tendsto_zero.1 (hE.approx_tendsto f)⟩
    have cauchy : ∀ (f : C(K, ℝ)) (s : ℕ → C(K, ℝ)), (∀ k, s k ∈ D) →
        Tendsto (fun k => ‖s k - f‖) atTop (𝓝 0) → CauchySeq fun k => l (s k) y :=
      fun f s hsD hs => hE.cauchy hsD (tendsto_iff_norm_sub_tendsto_zero.2 hs)
    have indep : ∀ s t : ℕ → C(K, ℝ), (∀ k, s k ∈ D) → (∀ k, t k ∈ D) →
        Tendsto (fun k => ‖s k - t k‖) atTop (𝓝 0) →
        Tendsto (fun k => l (s k) y - l (t k) y) atTop (𝓝 0) := by
      intro s t hsD htD hst
      refine squeeze_zero_norm (fun k => ?_) hst
      rw [Real.norm_eq_abs]
      exact lip _ (hsD k) _ (htD k)
    -- 一様近似の極限による延長
    have ext : ∃ m : C(K, ℝ) → ℝ, ∀ (f : C(K, ℝ)) (s : ℕ → C(K, ℝ)), (∀ k, s k ∈ D) →
        Tendsto (fun k => ‖s k - f‖) atTop (𝓝 0) → Tendsto (fun k => l (s k) y) atTop (𝓝 (m f)) := by
      choose ap hapD hap using approx
      refine ⟨fun f => limUnder atTop (fun k => l (ap f k) y), fun f s hsD hs => ?_⟩
      have h1 := (cauchy f (ap f) (hapD f) (hap f)).tendsto_limUnder
      have hd : Tendsto (fun k => ‖s k - ap f k‖) atTop (𝓝 0) := by
        have := (tendsto_iff_norm_sub_tendsto_zero.2 hs).sub
          (tendsto_iff_norm_sub_tendsto_zero.2 (hap f))
        rw [sub_self] at this
        simpa using tendsto_iff_norm_sub_tendsto_zero.1 this
      have h2 := indep s (ap f) hsD (hapD f) hd
      simpa using h2.add h1
    obtain ⟨m, hm⟩ := ext
    have m_D : ∀ f ∈ D, m f = l f y := fun f hf =>
      tendsto_nhds_unique (hm f (fun _ => f) (fun _ => hf) (by simp)) tendsto_const_nhds
    have m_lip : ∀ f g : C(K, ℝ), |m f - m g| ≤ ‖f - g‖ := by
      intro f g
      obtain ⟨s, hsD, hs⟩ := approx f
      obtain ⟨t, htD, ht⟩ := approx g
      have hlim : Tendsto (fun k => |l (s k) y - l (t k) y|) atTop (𝓝 |m f - m g|) :=
        ((hm f s hsD hs).sub (hm g t htD ht)).abs
      have hnorm : Tendsto (fun k => ‖s k - t k‖) atTop (𝓝 ‖f - g‖) :=
        ((tendsto_iff_norm_sub_tendsto_zero.2 hs).sub
          (tendsto_iff_norm_sub_tendsto_zero.2 ht)).norm
      exact le_of_tendsto_of_tendsto' hlim hnorm fun k => lip _ (hsD k) _ (htD k)
    have m_qlin : ∀ (f g : C(K, ℝ)) (a b : ℚ),
        m ((a : ℝ) • f + (b : ℝ) • g) = a * m f + b * m g := by
      intro f g a b
      obtain ⟨s, hsD, hs⟩ := approx f
      obtain ⟨t, htD, ht⟩ := approx g
      have hst : Tendsto (fun k => ‖((a : ℝ) • s k + (b : ℝ) • t k) - ((a : ℝ) • f + (b : ℝ) • g)‖)
          atTop (𝓝 0) := by
        rw [← tendsto_iff_norm_sub_tendsto_zero]
        exact ((tendsto_iff_norm_sub_tendsto_zero.2 hs).const_smul _).add
          ((tendsto_iff_norm_sub_tendsto_zero.2 ht).const_smul _)
      have h1 := hm _ (fun k => (a : ℝ) • s k + (b : ℝ) • t k)
        (fun k => _hDlin _ (hsD k) _ (htD k) a b) hst
      have h2 : Tendsto (fun k => l ((a : ℝ) • s k + (b : ℝ) • t k) y) atTop
          (𝓝 (a * m f + b * m g)) :=
        (((hm f s hsD hs).const_mul (a : ℝ)).add ((hm g t htD ht).const_mul (b : ℝ))).congr
          fun k => (ha _ (hsD k) _ (htD k) a b).symm
      exact tendsto_nhds_unique h1 h2
    have m_smul : ∀ (c : ℝ) (f : C(K, ℝ)), m (c • f) = c * m f := by
      intro c f
      -- 有理数の列 `q_n → c`
      have hex : ∀ n : ℕ, ∃ q : ℚ, c < q ∧ (q : ℝ) < c + 1 / ((n : ℝ) + 1) := fun n =>
        exists_rat_btwn (lt_add_of_pos_right c Nat.one_div_pos_of_nat)
      choose q hq1 hq2 using hex
      have hq : Tendsto (fun n => (q n : ℝ)) atTop (𝓝 c) := by
        refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds ?_
          (fun n => (hq1 n).le) (fun n => (hq2 n).le)
        simpa using (tendsto_const_nhds (x := c)).add
          (tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ))
      have hL : Tendsto (fun n => m ((q n : ℝ) • f)) atTop (𝓝 (m (c • f))) := by
        refine tendsto_iff_norm_sub_tendsto_zero.2
          (squeeze_zero (g := fun n => |(q n : ℝ) - c| * ‖f‖) (fun n => norm_nonneg _) (fun n => ?_) ?_)
        · rw [Real.norm_eq_abs]
          refine (m_lip _ _).trans (le_of_eq ?_)
          rw [← sub_smul, norm_smul, Real.norm_eq_abs]
        · have := (tendsto_iff_norm_sub_tendsto_zero.1 hq).mul_const ‖f‖
          simpa [Real.norm_eq_abs] using this
      have hR : Tendsto (fun n => m ((q n : ℝ) • f)) atTop (𝓝 (c * m f)) := by
        have e : ∀ n, m ((q n : ℝ) • f) = (q n : ℝ) * m f := fun n => by
          simpa using m_qlin f 0 (q n) 0
        simp only [e]
        exact hq.mul_const _
      exact tendsto_nhds_unique hL hR
    have _m_add : ∀ f g : C(K, ℝ), m (f + g) = m f + m g := fun f g => by
      simpa using m_qlin f g 1 1
    have m_rlin : ∀ (f g : C(K, ℝ)) (a b : ℝ), m (a • f + b • g) = a * m f + b * m g := by
      intro f g a b
      rw [_m_add, m_smul, m_smul]
    have m_one : m 1 = 1 := by rw [m_D 1 _hD1, hb]
    have _m_zero : m 0 = 0 := by simpa using m_smul 0 0
    have m_bound : ∀ f : C(K, ℝ), |m f| ≤ ‖f‖ := fun f => by simpa [_m_zero] using m_lip f 0
    have m_pos : ∀ f : C(K, ℝ), (∀ x, 0 ≤ f x) → 0 ≤ m f := by
      intro f hf
      have norm_le : ‖‖f‖ • (1 : C(K, ℝ)) - f‖ ≤ ‖f‖ := by
        refine (ContinuousMap.norm_le _ (norm_nonneg f)).2 fun x => ?_
        have hfx : f x ≤ ‖f‖ := (le_abs_self _).trans (f.norm_coe_le_norm x)
        simp only [ContinuousMap.sub_apply, ContinuousMap.smul_apply, ContinuousMap.one_apply,
          smul_eq_mul, mul_one, Real.norm_eq_abs]
        rw [abs_le]; constructor <;> linarith [hf x]
      have chain : 0 ≤ ‖f‖ - ‖‖f‖ • (1 : C(K, ℝ)) - f‖ ∧
          ‖f‖ - ‖‖f‖ • (1 : C(K, ℝ)) - f‖ ≤ ‖f‖ - m (‖f‖ • (1 : C(K, ℝ)) - f) ∧
          ‖f‖ - m (‖f‖ • (1 : C(K, ℝ)) - f) = m f := by
        have hb := (le_abs_self _).trans (m_bound (‖f‖ • (1 : C(K, ℝ)) - f))
        refine ⟨by linarith, by linarith, ?_⟩
        have h := m_rlin 1 f ‖f‖ (-1)
        rw [neg_one_smul, ← sub_eq_add_neg, m_one] at h
        rw [h]; ring
      linarith [chain.1, chain.2.1, chain.2.2]
    exact ⟨{ toFun := m, map_add' := _m_add, map_smul' := fun c f => by simpa using m_smul c f },
      m_pos, m_one, m_D⟩
  /- 5. y ∉ N では Riesz–Markov–Kakutani の表現定理で λ_y，y ∈ N では λ_y := δ_{x₀} -/
  obtain ⟨x₀⟩ : Nonempty K := inferInstance
  have _choice : ∀ y, ∃ ρ : Measure K, IsProbabilityMeasure ρ ∧
      (y ∉ N → ∀ f ∈ D, ∫ x, f x ∂ρ = l f y) ∧ (y ∈ N → ρ = Measure.dirac x₀) := by
    intro y
    by_cases hy : y ∈ N
    · exact ⟨Measure.dirac x₀, (dirac_spec x₀).1, fun h => absurd hy h, fun _ => rfl⟩
    · obtain ⟨L, hLpos, hL1, hLD⟩ := m_ext y hy
      obtain ⟨m, ⟨hm, hmL⟩, -⟩ := riesz_markov_kakutani L hLpos hL1
      exact ⟨m, hm, fun _ f hf => by rw [← hmL, hLD f hf], fun h => absurd h hy⟩
  have choice : ∃ lam : Y → Measure K, (∀ y, IsProbabilityMeasure (lam y)) ∧
      (∀ y, y ∉ N → ∀ f ∈ D, ∫ x, f x ∂lam y = l f y) ∧ (∀ y, y ∈ N → lam y = Measure.dirac x₀) :=
    ⟨fun y => (_choice y).choose, fun y => (_choice y).choose_spec.1,
      fun y => (_choice y).choose_spec.2.1, fun y => (_choice y).choose_spec.2.2⟩
  obtain ⟨lam, hlamP, hlamD, hlamN⟩ := choice
  /- 6. 連続関数に対する可測性と積分公式 -/
  have h6D : ∀ f ∈ D, Measurable (fun y => ∫ x, f x ∂lam y) ∧ ∀ B, MeasurableSet B →
      ∫ y in B, (∫ x, f x ∂lam y) ∂ν = ∫ z in univ ×ˢ B, f z.1 ∂π := by
    intro f hf
    have hcase : ∀ y, ∫ x, f x ∂lam y = if y ∈ N then f x₀ else l f y := by
      intro y
      split_ifs with hy
      · rw [hlamN y hy, integral_dirac' _ _ f.continuous.measurable.stronglyMeasurable]
      · exact hlamD y hy f hf
    have hm : Measurable (fun y => ∫ x, f x ∂lam y) := by
      simp only [hcase]
      exact Measurable.ite N_measurable measurable_const (l_measurable f)
    refine ⟨hm, fun B hB => ?_⟩
    have hae : (fun y => ∫ x, f x ∂lam y) =ᵐ[ν.restrict B] l f := by
      refine ae_restrict_of_ae ((measure_eq_zero_iff_ae_notMem.1 N_null).mono fun y hy => ?_)
      exact hlamD y hy f hf
    rw [integral_congr_ae hae, l_formula f B hB]
  have h6 : ∀ f : C(K, ℝ), Measurable (fun y => ∫ x, f x ∂lam y) ∧ ∀ B, MeasurableSet B →
      ∫ y in B, (∫ x, f x ∂lam y) ∂ν = ∫ z in univ ×ˢ B, f z.1 ∂π := by
    intro f
    -- `f_k ∈ D`，`‖f_k - f‖ → 0`
    obtain ⟨s, hsD, hs⟩ : ∃ s : ℕ → C(K, ℝ), (∀ k, s k ∈ D) ∧
        Tendsto (fun k => ‖s k - f‖) atTop (𝓝 0) := by
      have hex : ∀ k : ℕ, ∃ g ∈ D, dist f g < 1 / ((k : ℝ) + 1) :=
        fun k => _hDd.exists_dist_lt f Nat.one_div_pos_of_nat
      choose s hsD hsd using hex
      refine ⟨s, hsD, squeeze_zero (fun _ => norm_nonneg _) (fun k => ?_)
        tendsto_one_div_add_atTop_nhds_zero_nat⟩
      rw [← dist_eq_norm, dist_comm]; exact (hsd k).le
    -- すべての `y` で `|∫ f_k dλ_y - ∫ f dλ_y| ≤ ‖f_k - f‖`（`λ_y(K) = 1`）
    have hbd : ∀ y k, |∫ x, s k x ∂lam y - ∫ x, f x ∂lam y| ≤ ‖s k - f‖ := by
      intro y k
      rw [← integral_sub (integrable_cont _ _) (integrable_cont _ _)]
      exact abs_integral_le (lam y) (s k - f)
    have hpt : ∀ y, Tendsto (fun k => ∫ x, s k x ∂lam y) atTop (𝓝 (∫ x, f x ∂lam y)) :=
      fun y => tendsto_of_abs_sub_le (c := 1) hs fun k => by rw [mul_one]; exact hbd y k
    -- 可測関数の各点極限として Borel 可測
    have hmeas : Measurable (fun y => ∫ x, f x ∂lam y) :=
      measurable_of_tendsto_metrizable (fun k => (h6D (s k) (hsD k)).1) (tendsto_pi_nhds.2 hpt)
    have _hint : ∀ (B : Set Y) (g : C(K, ℝ)), Measurable (fun y => ∫ x, g x ∂lam y) →
        Integrable (fun y => ∫ x, g x ∂lam y) (ν.restrict B) := fun B g hg =>
      Integrable.of_bound hg.aestronglyMeasurable ‖g‖
        (Filter.Eventually.of_forall fun y => by rw [Real.norm_eq_abs]; exact abs_integral_le _ g)
    -- `|∫_B (∫ (f_k - f) dλ_y) dν| ≤ ‖f_k - f‖ ν(B)`
    have h1 : ∀ B, MeasurableSet B → Tendsto (fun k => ∫ y in B, (∫ x, s k x ∂lam y) ∂ν) atTop
        (𝓝 (∫ y in B, (∫ x, f x ∂lam y) ∂ν)) := by
      intro B _
      refine tendsto_of_abs_sub_le (c := ν.real B) hs fun k => ?_
      rw [← integral_sub (_hint B _ (h6D (s k) (hsD k)).1) (_hint B _ hmeas), ← Real.norm_eq_abs]
      exact norm_setIntegral_le_of_norm_le_const (measure_lt_top _ _) fun y _ => by
        rw [Real.norm_eq_abs]; exact hbd y k
    -- `|∫_{K×B} (f_k(x) - f(x)) dπ| ≤ ‖f_k - f‖ ν(B)`
    have h2 : ∀ B, MeasurableSet B → Tendsto (fun k => ∫ z in univ ×ˢ B, s k z.1 ∂π) atTop
        (𝓝 (∫ z in univ ×ˢ B, f z.1 ∂π)) := by
      intro B _
      refine tendsto_of_abs_sub_le (c := π.real (univ ×ˢ B)) hs fun k => ?_
      rw [← integral_sub (integrable_comp_fst _ _) (integrable_comp_fst _ _), ← Real.norm_eq_abs]
      exact norm_setIntegral_le_of_norm_le_const (measure_lt_top _ _) fun z _ => by
        have := (s k - f).norm_coe_le_norm z.1
        simpa using this
    exact ⟨hmeas, fun B hB =>
      tendsto_nhds_unique (h1 B hB) ((h2 B hB).congr fun k => ((h6D (s k) (hsD k)).2 B hB).symm)⟩
  /- 7. 閉集合と Borel 集合への拡張 -/
  have closed_case : ∀ A : Set K, IsClosed A → Measurable (fun y => lam y A) ∧
      ∀ B, MeasurableSet B → π (A ×ˢ B) = ∫⁻ y in B, lam y A ∂ν := by
    intro A hA
    -- `A = ∅` では明らか
    rcases A.eq_empty_or_nonempty with rfl | hne
    · exact ⟨by simp only [measure_empty]; exact measurable_const, fun B _ => by simp⟩
    obtain ⟨hcont, hbd01, -, hlim⟩ := closed_approx hne hA
    let u : ℕ → K → ℝ := fun n x => max (1 - n * distToSet x A) 0
    let _uc : ℕ → C(K, ℝ) := fun n => ⟨u n, hcont n⟩
    have hu : ∀ n x, |u n x| ≤ 1 := fun n x => by
      change |max (1 - n * distToSet x A) 0| ≤ 1
      exact abs_le.2 ⟨by linarith [(hbd01 n x).1], (hbd01 n x).2⟩
    -- `λ_y(K) = 1` なので有界収束定理から `∫ u_n dλ_y → λ_y(A)`
    have hpt : ∀ y, Tendsto (fun n => ∫ x, u n x ∂lam y) atTop (𝓝 (lam y A).toReal) := by
      intro y
      rw [← integral_indicatorOne (lam y) hA.measurableSet]
      exact (bounded_convergence (lam y) (fun n x => u n x) (indicatorOne A)
        (fun n => (hcont n).measurable) hlim 1 hu).2
    have hmR : Measurable (fun y => (lam y A).toReal) :=
      measurable_of_tendsto_metrizable (fun n => (h6 (_uc n)).1) (tendsto_pi_nhds.2 hpt)
    have hm : Measurable (fun y => lam y A) := by
      have e : (fun y => lam y A) = fun y => ENNReal.ofReal ((lam y A).toReal) :=
        funext fun y => (ENNReal.ofReal_toReal (measure_ne_top _ _)).symm
      rw [e]; exact hmR.ennreal_ofReal
    refine ⟨hm, fun B hB => ?_⟩
    -- 6 の積分公式に `f = u_n` を代入し，両辺で有界収束定理を適用する
    have hL : Tendsto (fun n => ∫ y in B, (∫ x, u n x ∂lam y) ∂ν) atTop
        (𝓝 (∫ y in B, (lam y A).toReal ∂ν)) :=
      (bounded_convergence (ν.restrict B) (fun n y => ∫ x, u n x ∂lam y) _
        (fun n => (h6 (_uc n)).1) hpt 1 fun n y => by
          have := norm_integral_le_of_norm_le_const (μ := lam y) (C := 1)
            (Filter.Eventually.of_forall fun x => by rw [Real.norm_eq_abs]; exact hu n x)
          simpa using this).2
    have hR : Tendsto (fun n => ∫ z in univ ×ˢ B, u n z.1 ∂π) atTop
        (𝓝 (∫ z in univ ×ˢ B, indicatorOne A z.1 ∂π)) :=
      (bounded_convergence (π.restrict (univ ×ˢ B)) (fun n z => u n z.1) _
        (fun n => (hcont n).measurable.comp measurable_fst) (fun z => hlim z.1) 1
        fun n z => hu n z.1).2
    have _heq := tendsto_nhds_unique hL (hR.congr fun n => ((h6 (_uc n)).2 B hB).symm)
    -- 左辺と右辺の計算
    have _hind : ∫ z in univ ×ˢ B, indicatorOne A z.1 ∂π = (π (A ×ˢ B)).toReal := by
      have e : (fun z : K × Y => indicatorOne A z.1) = (A ×ˢ (univ : Set Y)).indicator 1 := by
        funext z
        by_cases hz : z.1 ∈ A <;> simp [indicatorOne, Set.indicator, hz]
      rw [e, integral_indicator_one (hA.measurableSet.prod MeasurableSet.univ), Measure.real,
        Measure.restrict_apply (hA.measurableSet.prod MeasurableSet.univ), prod_inter_prod]
      simp
    have chain := And.intro _heq _hind
    have hfin : ∫⁻ y in B, lam y A ∂ν ≠ ∞ := by
      refine ((lintegral_mono fun y => prob_le_one).trans_lt ?_).ne
      simp [measure_lt_top]
    have hlint : ∫ y in B, (lam y A).toReal ∂ν = (∫⁻ y in B, lam y A ∂ν).toReal :=
      integral_toReal hm.aemeasurable (Filter.Eventually.of_forall fun y => measure_lt_top _ _)
    have heq := chain.1.trans chain.2
    rw [hlint] at heq
    exact ((ENNReal.toReal_eq_toReal_iff' hfin (measure_ne_top _ _)).1 heq).symm
  have borel_case : ∀ A : Set K, MeasurableSet A → Measurable (fun y => lam y A) ∧
      ∀ B, MeasurableSet B → π (A ×ˢ B) = ∫⁻ y in B, lam y A ∂ν := by
    let G : Set (Set K) := {A | MeasurableSet A ∧ Measurable (fun y => lam y A) ∧
      ∀ B, MeasurableSet B → π (A ×ˢ B) = ∫⁻ y in B, lam y A ∂ν}
    have G_univ : univ ∈ G := by
      -- `λ_y(K) = 1` と `π(K × B) = ν(B)` より `K ∈ 𝒢`
      refine ⟨MeasurableSet.univ, by simp only [measure_univ]; exact measurable_const,
        fun B hB => ?_⟩
      simp only [measure_univ, lintegral_const, one_mul, Measure.restrict_apply_univ]
      rw [hν B hB]
    have G_compl : ∀ A ∈ G, univ \ A ∈ G := by
      -- `λ_y(K ∖ A) = 1 - λ_y(A)`
      rintro A ⟨hA, hAm, hAf⟩
      have hc : ∀ y, lam y (univ \ A) = 1 - lam y A := fun y => by
        rw [measure_sdiff (subset_univ _) hA.nullMeasurableSet (measure_ne_top _ _), measure_univ]
      refine ⟨MeasurableSet.univ.diff hA, ?_, fun B hB => ?_⟩
      · simp only [hc]; exact measurable_const.sub hAm
      · have e : (univ \ A) ×ˢ B = univ ×ˢ B \ A ×ˢ B := by
          ext z; simp only [mem_prod, Set.mem_sdiff, mem_univ, true_and]; tauto
        rw [e, measure_sdiff (prod_mono (subset_univ _) le_rfl) (hA.prod hB).nullMeasurableSet
          (measure_ne_top _ _), hAf B hB]
        simp only [hc]
        rw [lintegral_sub hAm ?_ (Filter.Eventually.of_forall fun y => prob_le_one)]
        · simp only [lintegral_const, one_mul, Measure.restrict_apply_univ]
          rw [hν B hB]
        · refine ((lintegral_mono fun y => prob_le_one).trans_lt ?_).ne
          simp [measure_lt_top]
    have G_union : ∀ A : ℕ → Set K, (∀ n, A n ∈ G) → Pairwise (fun m n => Disjoint (A m) (A n)) →
        (⋃ n, A n) ∈ G := by
      -- 互いに素な `A_n ∈ 𝒢` の合併：可算加法性と単調収束定理
      intro A hA hdisj
      have hu : ∀ y, lam y (⋃ n, A n) = ∑' n, lam y (A n) :=
        fun y => measure_iUnion hdisj fun n => (hA n).1
      refine ⟨MeasurableSet.iUnion fun n => (hA n).1, ?_, fun B hB => ?_⟩
      · simp only [hu, ENNReal.tsum_eq_iSup_nat]
        exact Measurable.iSup fun N => Finset.measurable_sum _ fun n _ => (hA n).2.1
      · rw [iUnion_prod_const, measure_iUnion (fun m n hmn => Set.disjoint_prod.2
          (Or.inl (hdisj hmn))) fun n => (hA n).1.prod hB]
        simp only [hu]
        rw [lintegral_tsum fun n => (hA n).2.1.aemeasurable]
        exact tsum_congr fun n => (hA n).2.2 B hB
    have hG : IsLambdaSystem G := ⟨G_univ, G_compl, G_union⟩
    -- 閉集合の族 `ℱ` は π-系
    have hF : IsPiSystemTex {A : Set K | IsClosed A} :=
      ⟨⟨univ, isClosed_univ⟩, fun A hA B hB => IsClosed.inter hA hB⟩
    have hFG : {A : Set K | IsClosed A} ⊆ G := fun A hA =>
      ⟨IsClosed.measurableSet hA, closed_case A hA⟩
    -- `σ(ℱ) = Borel(K)`
    have hgen : (inferInstance : MeasurableSpace K) =
        MeasurableSpace.generateFrom {A : Set K | IsClosed A} :=
      BorelSpace.measurable_eq.trans borel_eq_generateFrom_isClosed
    intro A hA
    have hAG : A ∈ G := pi_lambda _ G hF hG hFG A (by rw [← hgen]; exact hA)
    exact hAG.2
  exact ⟨lam, hlamP, fun A hA => (borel_case A hA).1, fun A B hA hB => (borel_case A hA).2 B hB⟩

/-- `[0,∞]` 値の可測関数の級数は可測（部分和の上限）。 -/
private lemma measurable_tsum_ennreal {f : ℕ → Y → ℝ≥0∞} (hf : ∀ n, Measurable (f n)) :
    Measurable (fun y => ∑' n, f n y) := by
  simp only [ENNReal.tsum_eq_iSup_nat]
  exact Measurable.iSup fun N => Finset.measurable_sum _ fun n _ => hf n

/-- 存在の証明の 2：compact 集合 `K'` に含まれる可測集合 `E` について，
`π` の `E × 𝒴` への制限を `K' × 𝒴` 上の有限測度とみて補題 dis-compact を適用し，`𝒳` 上に延長する。
`ν_E(B) := π(E × B)` は `Measure.map Prod.snd (π.restrict (E ×ˢ univ))` で表す。 -/
private lemma step2_piece (π : Measure (X × Y)) [IsProbabilityMeasure π] {K' E : Set X}
    (hK : IsCompact K') (hne : K'.Nonempty) (hE : MeasurableSet E) (hEK : E ⊆ K') :
    ∃ lamn : Y → Measure X, (∀ y, IsProbabilityMeasure (lamn y)) ∧
      (∀ A, MeasurableSet A → Measurable (fun y => lamn y A)) ∧
      ∀ A B, MeasurableSet A → MeasurableSet B →
        π ((A ∩ E) ×ˢ B) = ∫⁻ y in B, lamn y A ∂(Measure.map Prod.snd (π.restrict (E ×ˢ univ))) := by
  set νE := Measure.map Prod.snd (π.restrict (E ×ˢ univ)) with hνE
  have hνE_apply : ∀ B, MeasurableSet B → νE B = π (E ×ˢ B) := fun B hB => by
    rw [hνE, Measure.map_apply measurable_snd hB, Measure.restrict_apply (measurable_snd hB),
      ← univ_prod, prod_inter_prod]
    simp
  obtain ⟨x₁, hx₁⟩ := hne
  have hKc : IsClosed K' := hK.isClosed
  have : CompactSpace K' := isCompact_iff_compactSpace.1 hK
  have : Nonempty K' := ⟨⟨x₁, hx₁⟩⟩
  -- `K' × 𝒴` は `𝒳 × 𝒴` の閉集合で，その Borel 集合は `𝒳 × 𝒴` の Borel 集合（注意 meas-subspace-borel）
  have hemb : MeasurableEmbedding (Subtype.val : K' → X) :=
    ⟨Subtype.val_injective, measurable_subtype_coe, fun S hS => ((subspace_borel hKc).1 S).1 hS⟩
  have hemb2 : MeasurableEmbedding (Prod.map (Subtype.val : K' → X) (id : Y → Y)) :=
    hemb.prodMap MeasurableEmbedding.id
  set ρ : Measure (K' × Y) := Measure.comap (Prod.map Subtype.val id) (π.restrict (E ×ˢ univ))
    with hρ
  have hρ_apply : ∀ S, ρ S = π (Prod.map Subtype.val id '' S ∩ E ×ˢ univ) := fun S => by
    rw [hρ, hemb2.comap_apply, Measure.restrict_apply' (hE.prod MeasurableSet.univ)]
  have hρ_rect : ∀ A B, MeasurableSet A →
      ρ ((Subtype.val ⁻¹' A : Set K') ×ˢ B) = π ((A ∩ E) ×ˢ B) := fun A B hA => by
    rw [hρ_apply]
    congr 1
    ext ⟨x, y⟩
    simp only [mem_inter_iff, mem_image, mem_prod, Prod.exists, Prod.map, id, Prod.mk.injEq,
      mem_preimage, Subtype.exists, mem_univ, and_true]
    constructor
    · rintro ⟨⟨a, ha, b, ⟨hab, hb⟩, rfl, rfl⟩, hxE⟩; exact ⟨⟨hab, hxE⟩, hb⟩
    · rintro ⟨⟨hxA, hxE⟩, hy⟩; exact ⟨⟨x, hEK hxE, y, ⟨hxA, hy⟩, rfl, rfl⟩, hxE⟩
  have : IsFiniteMeasure ρ := ⟨by
    rw [hρ_apply]; exact measure_lt_top _ _⟩
  have hρν : Measure.map Prod.snd ρ = νE := by
    ext B hB
    rw [Measure.map_apply measurable_snd hB, ← univ_prod, ← preimage_univ (f := Subtype.val),
      hρ_rect univ B MeasurableSet.univ, hνE_apply B hB, univ_inter]
  -- 補題 dis-compact を `K = K'` として適用する
  obtain ⟨lamt, hlamt, hlamtm, hlamtf⟩ := disintegration_compact ρ (Measure.map Prod.snd ρ)
    (fun B hB => by rw [Measure.map_apply measurable_snd hB, univ_prod])
  -- `λ^{(n)}_y(A) := λ̃^{(n)}_y(A ∩ K')` によって `𝒳` 上に延長する
  refine ⟨fun y => Measure.map Subtype.val (lamt y),
    fun y => (pushforward_spec measurable_subtype_coe (lamt y)).2 (hlamt y), fun A hA => ?_,
    fun A B hA hB => ?_⟩
  · have e : (fun y => Measure.map Subtype.val (lamt y) A) =
        fun y => lamt y (Subtype.val ⁻¹' A) := funext fun y => by
      rw [Measure.map_apply measurable_subtype_coe hA]
    rw [e]
    exact hlamtm _ (measurable_subtype_coe hA)
  · rw [← hρ_rect A B hA, hlamtf _ B (measurable_subtype_coe hA) hB, hρν]
    refine setLIntegral_congr_fun hB fun y _ => ?_
    rw [subspace_extend hKc (lamt y) A hA]
    congr 1
    ext x; simp

end General

/-- **[tex: thm:meas-disintegration] 存在の証明** -/
theorem disintegration_exists {X Y : Type*}
    [MetricSpace X] [MeasurableSpace X] [BorelSpace X] [CompleteSpace X] [TopologicalSpace.SeparableSpace X]
    [MetricSpace Y] [MeasurableSpace Y] [BorelSpace Y] [CompleteSpace Y] [TopologicalSpace.SeparableSpace Y]
    (π : Measure (X × Y)) [IsProbabilityMeasure π]
    (ν : Measure Y) (hν : ∀ B, MeasurableSet B → ν B = π (univ ×ˢ B)) :
    ∃ lam : Y → Measure X, (∀ y, IsProbabilityMeasure (lam y)) ∧
      (∀ A, MeasurableSet A → Measurable (fun y => lam y A)) ∧
      ∀ A B, MeasurableSet A → MeasurableSet B → π (A ×ˢ B) = ∫⁻ y in B, lam y A ∂ν := by
  classical
  have : IsProbabilityMeasure ν := ⟨by rw [hν _ MeasurableSet.univ, univ_prod_univ, measure_univ]⟩
  -- tex: π(𝒳 × 𝒴) = 1 より 𝒳 は空でないので，x₀ ∈ 𝒳 を固定する
  obtain ⟨x₀⟩ : Nonempty X := by
    by_contra h
    rw [not_nonempty_iff] at h
    have : (univ : Set (X × Y)) = ∅ := eq_empty_of_isEmpty _
    have _h1 := measure_univ (μ := π)
    rw [this, measure_empty] at _h1
    exact zero_ne_one _h1
  /- 1. compact 集合の列による分割 -/
  obtain ⟨μ, hμ⟩ : ∃ μ : Measure X, ∀ A, MeasurableSet A → μ A = π (A ×ˢ univ) :=
    ⟨Measure.map Prod.fst π, fun A hA => by rw [Measure.map_apply measurable_fst hA, prod_univ]⟩
  have : IsProbabilityMeasure μ := ⟨by rw [hμ _ MeasurableSet.univ, univ_prod_univ, measure_univ]⟩
  have htight : IsTight ({μ} : Set (Measure X)) := by
    refine (prokhorov {μ} (fun η hη => by
      rw [mem_singleton_iff.1 hη]; exact (inferInstance : IsProbabilityMeasure μ))).1 ?_
    intro η hη
    refine ⟨id, strictMono_id, μ, (inferInstance : IsProbabilityMeasure μ), fun f _ => ?_⟩
    have e : (fun j => ∫ x, f x ∂(η (id j))) = fun _ => ∫ x, f x ∂μ :=
      funext fun j => by rw [show η (id j) = μ from hη j]
    rw [e]; exact tendsto_const_nhds
  have hC : ∀ n : ℕ, ∃ C : Set X, IsCompact C ∧ μ (univ \ C) ≤ ENNReal.ofReal (1 / ((n : ℝ) + 1)) :=
    fun n => (htight _ Nat.one_div_pos_of_nat).imp fun C hC => ⟨hC.1, hC.2 μ rfl⟩
  choose C hCc hCμ using hC
  obtain ⟨K, hK0, hKs⟩ : ∃ K : ℕ → Set X, K 0 = ∅ ∧ ∀ n, K (n + 1) = K n ∪ C n :=
    ⟨fun n => Nat.rec ∅ (fun k Kk => Kk ∪ C k) n, rfl, fun _ => rfl⟩
  have hKc : ∀ n, IsCompact (K n) := by
    intro n; induction n with
    | zero => rw [hK0]; exact isCompact_empty
    | succ n ih => rw [hKs]; exact ih.union (hCc n)
  have _hKmono : Monotone K := monotone_nat_of_le_succ fun n => by
    rw [hKs]; exact subset_union_left
  have hKμ : ∀ n, μ (univ \ K (n + 1)) ≤ ENNReal.ofReal (1 / ((n : ℝ) + 1)) := fun n =>
    (measure_mono (sdiff_subset_sdiff_right (by rw [hKs]; exact subset_union_right))).trans (hCμ n)
  let E : ℕ → Set X := fun n => K (n + 1) \ K n
  have hEm : ∀ n, MeasurableSet (E n) := fun n =>
    (hKc (n + 1)).isClosed.measurableSet.diff (hKc n).isClosed.measurableSet
  have hEdisj : ∀ m n, m ≠ n → Disjoint (E m) (E n) := by
    have h : Pairwise (Function.onFun Disjoint E) := by
      rw [pairwise_disjoint_on]
      intro m n hmn
      refine Set.disjoint_left.2 fun x hxm hxn => hxn.2 ?_
      exact _hKmono (Nat.succ_le_of_lt hmn) hxm.1
    exact fun m n hmn => h hmn
  have hKnull : μ (⋃ n, K n)ᶜ = 0 := by
    have ht : Tendsto (fun n : ℕ => ENNReal.ofReal (1 / ((n : ℝ) + 1))) atTop (𝓝 0) := by
      have := ENNReal.tendsto_ofReal (tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ))
      rwa [ENNReal.ofReal_zero] at this
    refine le_antisymm (ge_of_tendsto' ht fun n => ?_) bot_le
    · refine (measure_mono ?_).trans (hKμ n)
      intro x hx
      exact ⟨mem_univ _, fun h => hx (mem_iUnion.2 ⟨n + 1, h⟩)⟩
  have hEU : (⋃ n, E n) = ⋃ n, K n := by
    ext x
    simp only [mem_iUnion]
    constructor
    · rintro ⟨n, hn⟩; exact ⟨n + 1, hn.1⟩
    · rintro ⟨m, hm⟩
      induction m with
      | zero => rw [hK0] at hm; exact absurd hm (notMem_empty x)
      | succ m ih =>
        rcases Classical.em (x ∈ K m) with hxm | hxm
        · exact ih hxm
        · exact ⟨m, hm, hxm⟩
  have hsplit : ∀ A B, MeasurableSet A → MeasurableSet B →
      π (A ×ˢ B) = ∑' n, π ((A ∩ E n) ×ˢ B) := by
    intro A B hA hB
    -- 覆われない部分を第1成分にもつ点の集合は `π`-零集合
    have hnull : π ((univ \ ⋃ n, K n) ×ˢ univ) = 0 := by
      rw [← hμ _ (MeasurableSet.univ.diff
        (MeasurableSet.iUnion fun n => (hKc n).isClosed.measurableSet))]
      rw [← compl_eq_univ_diff]; exact hKnull
    have _hnull' : π (Prod.fst ⁻¹' (⋃ n, K n))ᶜ = 0 := by
      rw [← preimage_compl, ← prod_univ, compl_eq_univ_diff]; exact hnull
    rw [← measure_inter_conull _hnull', ← measure_iUnion]
    · congr 1
      rw [← hEU]
      ext ⟨x, y⟩
      simp only [mem_inter_iff, mem_prod, mem_preimage, mem_iUnion]
      constructor
      · rintro ⟨⟨hx, hy⟩, n, hn⟩; exact ⟨n, ⟨hx, hn⟩, hy⟩
      · rintro ⟨n, ⟨hx, hn⟩, hy⟩; exact ⟨⟨hx, hy⟩, n, hn⟩
    · intro m n hmn
      exact Set.disjoint_prod.2 (Or.inl ((hEdisj m n hmn).mono inter_subset_right inter_subset_right))
    · exact fun n => (hA.inter (hEm n)).prod hB
  /- 2. 各部分での分解 -/
  obtain ⟨νs, _hνs⟩ : ∃ νs : ℕ → Measure Y,
      νs = fun n => Measure.map Prod.snd (π.restrict (E n ×ˢ univ)) := ⟨_, rfl⟩
  have hνs_apply : ∀ n B, MeasurableSet B → νs n B = π (E n ×ˢ B) := fun n B hB => by
    rw [_hνs, Measure.map_apply measurable_snd hB, Measure.restrict_apply (measurable_snd hB),
      ← univ_prod, prod_inter_prod]
    simp
  have pieces : ∀ n, ∃ lam : Y → Measure X, (∀ y, IsProbabilityMeasure (lam y)) ∧
      (∀ A, MeasurableSet A → Measurable (fun y => lam y A)) ∧
      ∀ A B, MeasurableSet A → MeasurableSet B → π ((A ∩ E n) ×ˢ B) = ∫⁻ y in B, lam y A ∂(νs n) := by
    intro n
    by_cases h0 : νs n univ = 0
    · -- `ν_n = 0` の場合：`δ_{x₀}` を用いれば両辺 `0`
      have hzero : ∀ A B, MeasurableSet A → MeasurableSet B → π ((A ∩ E n) ×ˢ B) = 0 := by
        intro A B _ _
        rw [hνs_apply n univ MeasurableSet.univ] at h0
        exact measure_mono_null (prod_mono inter_subset_right (subset_univ _)) h0
      have _hν0 : νs n = 0 := Measure.ext fun B hB => by
        rw [hνs_apply n B hB]
        simpa using hzero univ B MeasurableSet.univ hB
      refine ⟨fun _ => Measure.dirac x₀, fun _ => (dirac_spec x₀).1, fun A _ => measurable_const,
        fun A B hA hB => ?_⟩
      rw [hzero A B hA hB, _hν0]
      simp
    · -- `ν_n ≠ 0` の場合：`E_n ⊂ K_{n+1}` は空でない
      have hne : (K (n + 1)).Nonempty := by
        by_contra hK
        rw [not_nonempty_iff_eq_empty] at hK
        apply h0
        have hE0 : E n = ∅ := by
          show K (n + 1) \ K n = ∅
          rw [hK, empty_diff]
        rw [hνs_apply n univ MeasurableSet.univ, hE0, empty_prod, measure_empty]
      have _hEK : E n ⊆ K (n + 1) := sdiff_subset
      subst _hνs
      exact step2_piece π (hKc (n + 1)) hne (hEm n) _hEK
  obtain ⟨lamn, hlamn, hlamnm, hlamnf⟩ : ∃ lamn : ℕ → Y → Measure X,
      (∀ n y, IsProbabilityMeasure (lamn n y)) ∧
      (∀ n A, MeasurableSet A → Measurable (fun y => lamn n y A)) ∧
      ∀ n A B, MeasurableSet A → MeasurableSet B →
        π ((A ∩ E n) ×ˢ B) = ∫⁻ y in B, lamn n y A ∂(νs n) :=
    ⟨fun n => (pieces n).choose, fun n => (pieces n).choose_spec.1,
      fun n => (pieces n).choose_spec.2.1, fun n => (pieces n).choose_spec.2.2⟩
  /- 3. 重みを付けて足し合わせる -/
  have hνs_le : ∀ n B, MeasurableSet B → νs n B ≤ ν B := fun n B hB => by
    rw [hνs_apply n B hB, hν B hB]
    exact measure_mono (prod_mono (subset_univ _) le_rfl)
  have hνs_fin : ∀ n, IsFiniteMeasure (νs n) := fun n => ⟨by
    rw [hνs_apply n univ MeasurableSet.univ]; exact measure_lt_top _ _⟩
  have hνs_ac : ∀ n, AbsCont (νs n) ν := fun n B hB hB0 =>
    le_antisymm ((hνs_le n B hB).trans hB0.le) bot_le
  have hdens : ∀ n, ∃ g : Y → ℝ, Measurable g ∧ (∀ y, 0 ≤ g y) ∧
      ∀ B, MeasurableSet B → νs n B = ∫⁻ y in B, ENNReal.ofReal (g y) ∂ν := by
    intro n
    have := hνs_fin n
    obtain ⟨g, hm, h0, -, hB, -⟩ := radon_nikodym ν (νs n) (hνs_ac n)
    exact ⟨g, hm, h0, hB⟩
  obtain ⟨h, hhm, hh0, hhB⟩ : ∃ h : ℕ → Y → ℝ, (∀ n, Measurable (h n)) ∧ (∀ n y, 0 ≤ h n y) ∧
      ∀ n B, MeasurableSet B → νs n B = ∫⁻ y in B, ENNReal.ofReal (h n y) ∂ν :=
    ⟨fun n => (hdens n).choose, fun n => (hdens n).choose_spec.1,
      fun n => (hdens n).choose_spec.2.1, fun n => (hdens n).choose_spec.2.2⟩
  let s : Y → ℝ≥0∞ := fun y => ∑' n, ENNReal.ofReal (h n y)
  have hsm : Measurable s := measurable_tsum_ennreal fun n => (hhm n).ennreal_ofReal
  have hsB : ∀ B, MeasurableSet B → ∫⁻ y in B, s y ∂ν = ν B := by
    intro B hB
    rw [lintegral_tsum fun n => (hhm n).ennreal_ofReal.aemeasurable]
    have hsp := hsplit univ B MeasurableSet.univ hB
    simp only [univ_inter] at hsp
    rw [hν B hB, hsp]
    refine tsum_congr fun n => ?_
    rw [← hhB n B hB, hνs_apply n B hB]
  have hsfin : ∀ᵐ y ∂ν, s y < ∞ := by
    refine ae_lt_top hsm ?_
    have := hsB univ MeasurableSet.univ
    rw [Measure.restrict_univ] at this
    rw [this]; exact measure_ne_top _ _
  -- `s` の値が有限な点では実数に直し，`∞` の点では `0` とする
  let t : Y → ℝ := fun y => if s y < ∞ then (s y).toReal else 0
  have _ht_eq : ∀ y, t y = (s y).toReal := fun y => by
    simp only [t]
    split_ifs with hy
    · rfl
    · rw [not_lt_top_iff.1 hy, ENNReal.toReal_top]
  have ht_meas : Measurable t := by
    have e : t = fun y => (s y).toReal := funext _ht_eq
    rw [e]; exact hsm.ennreal_toReal
  have ht_int : Integrable t ν := by
    have e : t = fun y => (s y).toReal := funext _ht_eq
    rw [e]
    refine integrable_toReal_of_lintegral_ne_top hsm.aemeasurable ?_
    have := hsB univ MeasurableSet.univ
    rw [Measure.restrict_univ] at this
    rw [this]; exact measure_ne_top _ _
  have ht_B : ∀ B, MeasurableSet B → ∫ y in B, t y ∂ν = ∫ y in B, (1 : ℝ) ∂ν := by
    intro B hB
    have e : t = fun y => (s y).toReal := funext _ht_eq
    rw [e, integral_toReal hsm.aemeasurable (ae_restrict_of_ae hsfin), hsB B hB]
    simp [Measure.real]
  have ht1 : t =ᵐ[ν] fun _ => (1 : ℝ) :=
    ae_eq_of_setIntegral_eq ν _ _ ht_meas measurable_const ht_int (integrable_const _) ht_B
  have hs1 : ∀ᵐ y ∂ν, s y = 1 := by
    filter_upwards [hsfin, ht1] with y hy1 hy2
    rw [_ht_eq] at hy2
    rw [← ENNReal.ofReal_toReal hy1.ne, hy2, ENNReal.ofReal_one]
  let N : Set Y := {y | s y ≠ 1}
  have hNm : MeasurableSet N := (hsm (measurableSet_singleton 1)).compl
  have hN0 : ν N = 0 := ae_iff.1 hs1
  let lam : Y → Measure X := fun y =>
    if y ∈ N then Measure.dirac x₀ else Measure.sum fun n => ENNReal.ofReal (h n y) • lamn n y
  have hlam_apply : ∀ y, y ∉ N → ∀ A, MeasurableSet A →
      lam y A = ∑' n, ENNReal.ofReal (h n y) * lamn n y A := fun y hy A hA => by
    simp only [lam, hy, ↓reduceIte, Measure.sum_apply _ hA, FunLike.coe_smul, Pi.smul_apply, smul_eq_mul]
  have lam_univ : ∀ y, y ∉ N → lam y univ = s y := fun y hy => by
    rw [hlam_apply y hy univ MeasurableSet.univ]
    simp only [measure_univ, mul_one, s]
  have lam_prob : ∀ y, IsProbabilityMeasure (lam y) := fun y => by
    by_cases hy : y ∈ N
    · simp only [lam, hy, ↓reduceIte]; exact (dirac_spec x₀).1
    · refine ⟨?_⟩
      rw [lam_univ y hy]
      exact not_not.1 hy
  have lam_meas : ∀ A, MeasurableSet A → Measurable (fun y => lam y A) := fun A hA => by
    have e : (fun y => lam y A) = fun y =>
        if y ∈ N then Measure.dirac x₀ A else ∑' n, ENNReal.ofReal (h n y) * lamn n y A :=
      funext fun y => by
        by_cases hy : y ∈ N
        · simp only [lam, hy, ↓reduceIte]
        · rw [hlam_apply y hy A hA]; simp only [hy, ↓reduceIte]
    rw [e]
    exact Measurable.ite hNm measurable_const
      (measurable_tsum_ennreal fun n => (hhm n).ennreal_ofReal.mul (hlamnm n A hA))
  have lam_formula : ∀ A B, MeasurableSet A → MeasurableSet B →
      π (A ×ˢ B) = ∫⁻ y in B, lam y A ∂ν := by
    intro A B hA hB
    have _hae : ∀ᵐ y ∂ν.restrict B, lam y A = ∑' n, lamn n y A * ENNReal.ofReal (h n y) := by
      refine ae_restrict_of_ae ((measure_eq_zero_iff_ae_notMem.1 hN0).mono fun y hy => ?_)
      rw [hlam_apply y hy A hA]
      exact tsum_congr fun n => mul_comm _ _
    have _hmeas : ∀ n, AEMeasurable (fun y => lamn n y A * ENNReal.ofReal (h n y)) (ν.restrict B) :=
      fun n => ((hlamnm n A hA).mul (hhm n).ennreal_ofReal).aemeasurable
    -- `ν(N) = 0` と単調収束定理
    have _sum_eq : ∫⁻ y in B, lam y A ∂ν = ∑' n, ∫⁻ y in B, lamn n y A * ENNReal.ofReal (h n y) ∂ν := by
      rw [lintegral_congr_ae _hae, lintegral_tsum _hmeas]
    -- 系 rn-density-integral
    have dens_eq : ∀ n, ∫⁻ y in B, lamn n y A * ENNReal.ofReal (h n y) ∂ν =
        ∫⁻ y in B, lamn n y A ∂(νs n) := by
      intro n
      have hdi := density_integral ν (νs n) (h n) (hhm n) (hh0 n) (hhB n)
        (B.indicator fun y => lamn n y A) ((hlamnm n A hA).indicator hB)
      rw [lintegral_indicator hB] at hdi
      rw [hdi, ← lintegral_indicator hB]
      congr 1
      funext y
      by_cases hy : y ∈ B <;> simp [hy]
    -- 9 と 8 の分割
    have piece_eq : ∀ n, ∫⁻ y in B, lamn n y A ∂(νs n) = π ((A ∩ E n) ×ˢ B) :=
      fun n => (hlamnf n A B hA hB).symm
    have chain : ∫⁻ y in B, lam y A ∂ν = ∑' n, ∫⁻ y in B, lamn n y A * ENNReal.ofReal (h n y) ∂ν ∧
        ∑' n, ∫⁻ y in B, lamn n y A * ENNReal.ofReal (h n y) ∂ν =
          ∑' n, ∫⁻ y in B, lamn n y A ∂(νs n) ∧
        ∑' n, ∫⁻ y in B, lamn n y A ∂(νs n) = ∑' n, π ((A ∩ E n) ×ˢ B) ∧
        ∑' n, π ((A ∩ E n) ×ˢ B) = π (A ×ˢ B) :=
      ⟨_sum_eq, tsum_congr dens_eq, tsum_congr piece_eq, (hsplit A B hA hB).symm⟩
    exact (chain.1.trans (chain.2.1.trans (chain.2.2.1.trans chain.2.2.2))).symm
  exact ⟨lam, lam_prob, lam_meas, lam_formula⟩

/-- **[tex: thm:meas-disintegration] 一意性の証明** -/
theorem disintegration_unique {X Y : Type*}
    [MetricSpace X] [MeasurableSpace X] [BorelSpace X] [CompleteSpace X] [TopologicalSpace.SeparableSpace X]
    [MetricSpace Y] [MeasurableSpace Y] [BorelSpace Y] [CompleteSpace Y] [TopologicalSpace.SeparableSpace Y]
    (π : Measure (X × Y)) [IsProbabilityMeasure π]
    (ν : Measure Y) (hν : ∀ B, MeasurableSet B → ν B = π (univ ×ˢ B)) :
    ∀ lam lam' : Y → Measure X,
      (∀ y, IsProbabilityMeasure (lam y)) →
      (∀ A, MeasurableSet A → Measurable (fun y => lam y A)) →
      (∀ A B, MeasurableSet A → MeasurableSet B → π (A ×ˢ B) = ∫⁻ y in B, lam y A ∂ν) →
      (∀ y, IsProbabilityMeasure (lam' y)) →
      (∀ A, MeasurableSet A → Measurable (fun y => lam' y A)) →
      (∀ A B, MeasurableSet A → MeasurableSet B → π (A ×ˢ B) = ∫⁻ y in B, lam' y A ∂ν) →
      ∃ N : Set Y, MeasurableSet N ∧ ν N = 0 ∧ ∀ y ∉ N, lam y = lam' y := by
  classical
  have : IsProbabilityMeasure ν := ⟨by rw [hν _ MeasurableSet.univ, univ_prod_univ, measure_univ]⟩
  intro lam lam' hlam hlamm hlamf hlam' hlamm' hlamf'
  -- `A` を固定すると `N_A := {y ∣ λ_y(A) ≠ λ'_y(A)}` は Borel 零集合
  have hNA : ∀ A, MeasurableSet A → MeasurableSet {y | lam y A ≠ lam' y A} ∧
      ν {y | lam y A ≠ lam' y A} = 0 := by
    intro A hA
    have hae : (fun y => (lam y A).toReal) =ᵐ[ν] fun y => (lam' y A).toReal := by
      refine ae_eq_of_setIntegral_eq ν _ _ (hlamm A hA).ennreal_toReal
        (hlamm' A hA).ennreal_toReal ?_ ?_ fun B hB => ?_
      · refine Integrable.of_bound (hlamm A hA).ennreal_toReal.aestronglyMeasurable 1
          (Filter.Eventually.of_forall fun y => ?_)
        rw [Real.norm_eq_abs, abs_of_nonneg ENNReal.toReal_nonneg]
        exact ENNReal.toReal_le_of_le_ofReal zero_le_one (by simpa using prob_le_one)
      · refine Integrable.of_bound (hlamm' A hA).ennreal_toReal.aestronglyMeasurable 1
          (Filter.Eventually.of_forall fun y => ?_)
        rw [Real.norm_eq_abs, abs_of_nonneg ENNReal.toReal_nonneg]
        exact ENNReal.toReal_le_of_le_ofReal zero_le_one (by simpa using prob_le_one)
      rw [integral_toReal (hlamm A hA).aemeasurable
          (Filter.Eventually.of_forall fun y => measure_lt_top _ _),
        integral_toReal (hlamm' A hA).aemeasurable
          (Filter.Eventually.of_forall fun y => measure_lt_top _ _),
        ← hlamf A B hA hB, ← hlamf' A B hA hB]
    have e : {y | lam y A ≠ lam' y A} = {y | (lam y A).toReal ≠ (lam' y A).toReal} := by
      ext y
      simp only [mem_ofPred_eq, ne_eq]
      rw [ENNReal.toReal_eq_toReal_iff' (measure_ne_top _ _) (measure_ne_top _ _)]
    rw [e]
    exact ⟨measurableSet_ne_real (hlamm A hA).ennreal_toReal (hlamm' A hA).ennreal_toReal,
      ae_iff.1 hae⟩
  -- `Borel(𝒳)` を生成する可算な π-系 `ℰ`
  obtain ⟨ℰ, hℰc, hℰpi, hℰgen⟩ := countable_generator (X := X)
  have hℰm : ∀ A ∈ ℰ, MeasurableSet A := fun A hA => by
    have h := MeasurableSpace.measurableSet_generateFrom hA
    rwa [← hℰgen] at h
  -- tex: N := ⋃_{A ∈ ℰ} N_A
  let N : Set Y := ⋃ A ∈ ℰ, {y | lam y A ≠ lam' y A}
  have N_measurable : MeasurableSet N := MeasurableSet.biUnion hℰc fun A hA => (hNA A (hℰm A hA)).1
  have N_null : ν N = 0 := (measure_biUnion_null_iff hℰc).2 fun A hA => (hNA A (hℰm A hA)).2
  -- tex: y ∉ N では λ_y, λ'_y は ℰ 上で一致する確率測度なので，一致定理より λ_y = λ'_y
  have agree : ∀ y, y ∉ N → lam y = lam' y := fun y hy => by
    refine measure_eq_of_piSystem ℰ hℰgen hℰpi (lam y) (lam' y) (by simp) fun A hA => ?_
    by_contra hne
    exact hy (mem_biUnion hA hne)
  exact ⟨N, N_measurable, N_null, agree⟩

/-- **[tex: thm:meas-disintegration]** 測度分解定理（接着補題で用いる形）。存在と `ν`-a.e. の一意性。
第2周辺分布 `ν` は tex どおり `ν(B) := π(𝒳 × B)`（`B ∈ 𝓑(𝒴)`）で定める。 -/
theorem disintegration {X Y : Type*}
    [MetricSpace X] [MeasurableSpace X] [BorelSpace X] [CompleteSpace X] [TopologicalSpace.SeparableSpace X]
    [MetricSpace Y] [MeasurableSpace Y] [BorelSpace Y] [CompleteSpace Y] [TopologicalSpace.SeparableSpace Y]
    (π : Measure (X × Y)) [IsProbabilityMeasure π]
    (ν : Measure Y) (hν : ∀ B, MeasurableSet B → ν B = π (univ ×ˢ B)) :
    (∃ lam : Y → Measure X, (∀ y, IsProbabilityMeasure (lam y)) ∧
      (∀ A, MeasurableSet A → Measurable (fun y => lam y A)) ∧
      ∀ A B, MeasurableSet A → MeasurableSet B → π (A ×ˢ B) = ∫⁻ y in B, lam y A ∂ν) ∧
    ∀ lam lam' : Y → Measure X,
      (∀ y, IsProbabilityMeasure (lam y)) →
      (∀ A, MeasurableSet A → Measurable (fun y => lam y A)) →
      (∀ A B, MeasurableSet A → MeasurableSet B → π (A ×ˢ B) = ∫⁻ y in B, lam y A ∂ν) →
      (∀ y, IsProbabilityMeasure (lam' y)) →
      (∀ A, MeasurableSet A → Measurable (fun y => lam' y A)) →
      (∀ A B, MeasurableSet A → MeasurableSet B → π (A ×ˢ B) = ∫⁻ y in B, lam' y A ∂ν) →
      ∃ N : Set Y, MeasurableSet N ∧ ν N = 0 ∧ ∀ y ∉ N, lam y = lam' y := by
  exact ⟨disintegration_exists π ν hν, disintegration_unique π ν hν⟩

end Wasserstein
