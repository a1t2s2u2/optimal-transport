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

/-- (1) より `ν(B) = 0` ならば `ν_{f⁺}(B) = 0`，すなわち `ν_{f⁺} ≪ ν`。 -/
private lemma nuPos_absCont (π : Measure (K × Y)) (f : C(K, ℝ)) :
    AbsCont (nuPos π f) (Measure.map Prod.snd π) := by
  intro B hB h0
  rw [map_snd_apply π hB] at h0
  rw [nuPos_apply π f hB]
  exact setLIntegral_measure_zero _ _ h0

/-- 1：Radon–Nikodym の定理による密度 `l_{f⁺} = dν_{f⁺}/dν` の存在（零関数には `l_0 = 0` を選ぶ）。 -/
private lemma exists_lPos (π : Measure (K × Y)) [IsFiniteMeasure π] (f : C(K, ℝ)) :
    ∃ g : Y → ℝ, Measurable g ∧ (∀ y, 0 ≤ g y) ∧ Integrable g (Measure.map Prod.snd π) ∧
      ∀ B, MeasurableSet B → nuPos π f B = ∫⁻ y in B, ENNReal.ofReal (g y) ∂(Measure.map Prod.snd π) := by
  by_cases hf : f = 0
  · -- `l_0 = 0`
    refine ⟨fun _ => 0, measurable_const, fun _ => le_rfl, integrable_zero _ _ _, fun B hB => ?_⟩
    rw [nuPos_apply π f hB, hf]
    simp
  · have := nuPos_finite π f
    obtain ⟨g, hg, hg0, hgi, hgB, -⟩ :=
      radon_nikodym (Measure.map Prod.snd π) (nuPos π f) (nuPos_absCont π f)
    exact ⟨g, hg, hg0, hgi, hgB⟩

/-- `l_{f⁺}`。 -/
private noncomputable def lPos (π : Measure (K × Y)) [IsFiniteMeasure π] (f : C(K, ℝ)) : Y → ℝ :=
  Classical.choose (exists_lPos π f)

private lemma lPos_spec (π : Measure (K × Y)) [IsFiniteMeasure π] (f : C(K, ℝ)) :
    Measurable (lPos π f) ∧ (∀ y, 0 ≤ lPos π f y) ∧ Integrable (lPos π f) (Measure.map Prod.snd π) ∧
      ∀ B, MeasurableSet B →
        nuPos π f B = ∫⁻ y in B, ENNReal.ofReal (lPos π f y) ∂(Measure.map Prod.snd π) :=
  Classical.choose_spec (exists_lPos π f)

/-- 1：`l_f := l_{f⁺} - l_{f⁻}`（`f⁻ = (-f)⁺`）。 -/
private noncomputable def lFun (π : Measure (K × Y)) [IsFiniteMeasure π] (f : C(K, ℝ)) : Y → ℝ :=
  fun y => lPos π f y - lPos π (-f) y

private lemma lFun_measurable (π : Measure (K × Y)) [IsFiniteMeasure π] (f : C(K, ℝ)) :
    Measurable (lFun π f) :=
  (lPos_spec π f).1.sub (lPos_spec π (-f)).1

private lemma lFun_integrable (π : Measure (K × Y)) [IsFiniteMeasure π] (f : C(K, ℝ)) :
    Integrable (lFun π f) (Measure.map Prod.snd π) :=
  (lPos_spec π f).2.2.1.sub (lPos_spec π (-f)).2.2.1

/-- `∫_B l_{f⁺} dν = ν_{f⁺}(B)`（実数値）。 -/
private lemma setIntegral_lPos (π : Measure (K × Y)) [IsFiniteMeasure π] (f : C(K, ℝ))
    {B : Set Y} (hB : MeasurableSet B) :
    ∫ y in B, lPos π f y ∂(Measure.map Prod.snd π) =
      (∫⁻ z in univ ×ˢ B, ENNReal.ofReal (f z.1) ∂π).toReal := by
  rw [integral_eq_lintegral_of_nonneg_ae (Filter.Eventually.of_forall (lPos_spec π f).2.1)
    (lPos_spec π f).1.aestronglyMeasurable, ← (lPos_spec π f).2.2.2 B hB, nuPos_apply π f hB]

/-- (2)：`ν_f(B) = ∫_B l_f dν`。 -/
private lemma setIntegral_lFun (π : Measure (K × Y)) [IsFiniteMeasure π] (f : C(K, ℝ))
    {B : Set Y} (hB : MeasurableSet B) :
    ∫ y in B, lFun π f y ∂(Measure.map Prod.snd π) = ∫ z in univ ×ˢ B, f z.1 ∂π := by
  unfold lFun
  rw [integral_sub (lPos_spec π f).2.2.1.integrableOn (lPos_spec π (-f)).2.2.1.integrableOn,
    setIntegral_lPos π f hB, setIntegral_lPos π (-f) hB,
    integral_eq_lintegral_pos_part_sub_lintegral_neg_part (integrable_comp_fst _ f)]
  simp

/-! #### 2. `f ↦ l_f` の性質 -/

/-- (a) 線形性：`l_{af+bg} = a l_f + b l_g`（`ν`-a.e.）。 -/
private lemma lFun_linear (π : Measure (K × Y)) [IsFiniteMeasure π] (f g : C(K, ℝ)) (a b : ℝ) :
    lFun π (a • f + b • g) =ᵐ[Measure.map Prod.snd π] fun y => a * lFun π f y + b * lFun π g y := by
  refine ae_eq_of_setIntegral_eq _ _ _ (lFun_measurable π _)
    (((lFun_measurable π f).const_mul a).add ((lFun_measurable π g).const_mul b))
    (lFun_integrable π _) (((lFun_integrable π f).const_mul a).add ((lFun_integrable π g).const_mul b))
    (fun B hB => ?_)
  rw [setIntegral_lFun π _ hB, integral_add ((lFun_integrable π f).const_mul a).integrableOn
    ((lFun_integrable π g).const_mul b).integrableOn, integral_const_mul, integral_const_mul,
    setIntegral_lFun π f hB, setIntegral_lFun π g hB, ← integral_const_mul, ← integral_const_mul,
    ← integral_add ((integrable_comp_fst _ f).const_mul a) ((integrable_comp_fst _ g).const_mul b)]
  simp

/-- (b) 定数関数の値：`l_1 = 1`（`ν`-a.e.）。 -/
private lemma lFun_one (π : Measure (K × Y)) [IsFiniteMeasure π] :
    lFun π (1 : C(K, ℝ)) =ᵐ[Measure.map Prod.snd π] fun _ => (1 : ℝ) := by
  refine ae_eq_of_setIntegral_eq _ _ _ (lFun_measurable π _) measurable_const
    (lFun_integrable π _) (integrable_const _) (fun B hB => ?_)
  rw [setIntegral_lFun π _ hB]
  simp [Measure.real, Measure.restrict_apply MeasurableSet.univ, map_snd_apply π hB]

/-- (1) と (2)：`|∫_B l_f dν| ≤ ‖f‖ ν(B)`。 -/
private lemma abs_setIntegral_lFun_le (π : Measure (K × Y)) [IsFiniteMeasure π] (f : C(K, ℝ))
    {B : Set Y} (hB : MeasurableSet B) :
    |∫ y in B, lFun π f y ∂(Measure.map Prod.snd π)| ≤ ‖f‖ * (Measure.map Prod.snd π B).toReal := by
  rw [setIntegral_lFun π f hB, map_snd_apply π hB, ← Real.norm_eq_abs]
  exact norm_setIntegral_le_of_norm_le_const (measure_lt_top _ _) fun z _ => f.norm_coe_le_norm z.1

/-- (c) 有界性：`|l_f| ≤ ‖f‖`（`ν`-a.e.）。補題「積分の比較による各点評価」を `u = l_f, -l_f` に用いる。 -/
private lemma lFun_bound (π : Measure (K × Y)) [IsFiniteMeasure π] (f : C(K, ℝ)) :
    ∀ᵐ y ∂(Measure.map Prod.snd π), |lFun π f y| ≤ ‖f‖ := by
  have h1 := pointwise_bound (Measure.map Prod.snd π) (lFun π f) (lFun_measurable π f)
    (lFun_integrable π f) ‖f‖ fun B hB =>
      (le_abs_self _).trans (abs_setIntegral_lFun_le π f hB)
  have h2 := pointwise_bound (Measure.map Prod.snd π) (fun y => -lFun π f y)
    (lFun_measurable π f).neg (lFun_integrable π f).neg ‖f‖ fun B hB => by
      rw [integral_neg]
      exact (neg_le_abs _).trans (abs_setIntegral_lFun_le π f hB)
  filter_upwards [h1, h2] with y hy1 hy2
  exact abs_le.2 ⟨by linarith, hy1⟩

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

/-- `m_y(f) := lim_k m_y(f_k)`。 -/
private noncomputable def ext (h : ExtHyp D φ) (f : C(K, ℝ)) : ℝ :=
  limUnder atTop fun k => φ (h.approx f k)

/-- 極限は近似列によらない：`g_k ∈ D`，`g_k → f` ならば `m_y(g_k) → m_y(f)`。 -/
private lemma tendsto_ext (h : ExtHyp D φ) {g : ℕ → C(K, ℝ)} (hgD : ∀ k, g k ∈ D) {f : C(K, ℝ)}
    (hg : Tendsto g atTop (𝓝 f)) : Tendsto (fun k => φ (g k)) atTop (𝓝 (h.ext f)) := by
  -- `ℝ` の完備性から `m_y(f_k)` は収束する
  have h0 : Tendsto (fun k => φ (h.approx f k)) atTop (𝓝 (h.ext f)) := by
    obtain ⟨ℓ, hℓ⟩ := cauchySeq_tendsto_of_complete
      (h.cauchy (h.approx_mem f) (h.approx_tendsto f))
    exact tendsto_nhds_limUnder ⟨ℓ, hℓ⟩
  refine h0.congr_dist ?_
  have hd : Tendsto (fun k => dist (h.approx f k) (g k)) atTop (𝓝 0) := by
    have := (h.approx_tendsto f).dist hg
    simpa using this
  refine squeeze_zero (fun _ => dist_nonneg) (fun k => ?_) hd
  rw [Real.dist_eq, dist_eq_norm]
  exact h.lip (h.approx_mem f k) (hgD k)

/-- `f ∈ D` なら定数列を取れるので，元の値と一致する。 -/
private lemma ext_eq (h : ExtHyp D φ) {f : C(K, ℝ)} (hf : f ∈ D) : h.ext f = φ f :=
  tendsto_nhds_unique (h.tendsto_ext (fun _ => hf) tendsto_const_nhds) tendsto_const_nhds

/-- 有理係数についての線形性は極限で保たれる。 -/
private lemma ext_lin (h : ExtHyp D φ) (f g : C(K, ℝ)) (a b : ℚ) :
    h.ext ((a : ℝ) • f + (b : ℝ) • g) = a * h.ext f + b * h.ext g := by
  have hs : Tendsto (fun k => (a : ℝ) • h.approx f k + (b : ℝ) • h.approx g k) atTop
      (𝓝 ((a : ℝ) • f + (b : ℝ) • g)) :=
    ((h.approx_tendsto f).const_smul _).add ((h.approx_tendsto g).const_smul _)
  have h1 := h.tendsto_ext (fun k => h.lin_mem _ (h.approx_mem f k) _ (h.approx_mem g k) a b) hs
  have h2 : Tendsto (fun k => (a : ℝ) * φ (h.approx f k) + b * φ (h.approx g k)) atTop
      (𝓝 (a * h.ext f + b * h.ext g)) :=
    ((h.tendsto_ext (h.approx_mem f) (h.approx_tendsto f)).const_mul _).add
      ((h.tendsto_ext (h.approx_mem g) (h.approx_tendsto g)).const_mul _)
  refine tendsto_nhds_unique h1 (h2.congr fun k => ?_)
  rw [h.lin _ (h.approx_mem f k) _ (h.approx_mem g k)]

/-- `|m_y(f) - m_y(g)| ≤ ‖f - g‖` は極限で保たれる。 -/
private lemma ext_lip (h : ExtHyp D φ) (f g : C(K, ℝ)) : |h.ext f - h.ext g| ≤ ‖f - g‖ := by
  have h1 : Tendsto (fun k => |φ (h.approx f k) - φ (h.approx g k)|) atTop
      (𝓝 |h.ext f - h.ext g|) :=
    ((h.tendsto_ext (h.approx_mem f) (h.approx_tendsto f)).sub
      (h.tendsto_ext (h.approx_mem g) (h.approx_tendsto g))).abs
  have h2 : Tendsto (fun k => ‖h.approx f k - h.approx g k‖) atTop (𝓝 ‖f - g‖) :=
    ((h.approx_tendsto f).sub (h.approx_tendsto g)).norm
  exact le_of_tendsto_of_tendsto' h1 h2 fun k => h.lip (h.approx_mem f k) (h.approx_mem g k)

private lemma ext_add (h : ExtHyp D φ) (f g : C(K, ℝ)) : h.ext (f + g) = h.ext f + h.ext g := by
  have := h.ext_lin f g 1 1
  simpa using this

private lemma ext_zero (h : ExtHyp D φ) : h.ext 0 = 0 := by
  have := h.ext_lin 0 0 0 0
  simpa using this

/-- 実数 `a` に有理数列 `q_j → a` を取れば `m_y(af) = a m_y(f)`。 -/
private lemma ext_smul (h : ExtHyp D φ) (c : ℝ) (f : C(K, ℝ)) : h.ext (c • f) = c * h.ext f := by
  refine eq_of_forall_dist_le fun ε hε => ?_
  set C := ‖f‖ + |h.ext f| + 1 with hC
  have hC0 : 0 < C := by positivity
  obtain ⟨q, hq1, hq2⟩ := exists_rat_btwn (show c - ε / C < c + ε / C by
    have : 0 < ε / C := div_pos hε hC0; linarith)
  have hcq : |c - q| ≤ ε / C := by rw [abs_le]; constructor <;> linarith
  -- `m_y(q f) = q m_y(f)`
  have hqf : h.ext ((q : ℝ) • f) = q * h.ext f := by
    have := h.ext_lin f f q 0
    simpa using this
  have e1 : |h.ext (c • f) - h.ext ((q : ℝ) • f)| ≤ |c - q| * ‖f‖ := by
    refine (h.ext_lip _ _).trans (le_of_eq ?_)
    rw [← sub_smul, norm_smul, Real.norm_eq_abs]
  rw [Real.dist_eq]
  calc |h.ext (c • f) - c * h.ext f|
      = |(h.ext (c • f) - h.ext ((q : ℝ) • f)) + (q - c) * h.ext f| := by rw [hqf]; ring_nf
    _ ≤ |h.ext (c • f) - h.ext ((q : ℝ) • f)| + |(q - c) * h.ext f| := abs_add_le _ _
    _ ≤ |c - q| * ‖f‖ + |c - q| * |h.ext f| := by
        rw [abs_mul, abs_sub_comm (q : ℝ) c]; linarith
    _ ≤ |c - q| * C := by rw [hC]; nlinarith [abs_nonneg (c - q)]
    _ ≤ ε / C * C := mul_le_mul_of_nonneg_right hcq hC0.le
    _ = ε := div_mul_cancel₀ ε hC0.ne'

/-- `m_y : C(K) → ℝ` は実線形。 -/
private noncomputable def extLin (h : ExtHyp D φ) : C(K, ℝ) →ₗ[ℝ] ℝ where
  toFun := h.ext
  map_add' := h.ext_add
  map_smul' c f := by rw [h.ext_smul]; rfl

/-- `m_y(1) = 1` と `|m_y(f)| ≤ ‖f‖` から，`m_y` は正値。 -/
private lemma extLin_pos (h : ExtHyp D φ) (f : C(K, ℝ)) (hf : ∀ x, 0 ≤ f x) : 0 ≤ h.extLin f := by
  set M := ‖f‖
  have hM : 0 ≤ M := norm_nonneg _
  -- `0 ≤ M 1 - f ≤ M 1` より `‖M 1 - f‖ ≤ M`
  have hnorm : ‖M • (1 : C(K, ℝ)) - f‖ ≤ M := by
    refine (ContinuousMap.norm_le _ hM).2 fun x => ?_
    have hfx : f x ≤ M := (le_abs_self _).trans (f.norm_coe_le_norm x)
    simp only [ContinuousMap.sub_apply, ContinuousMap.smul_apply, ContinuousMap.one_apply,
      smul_eq_mul, mul_one, Real.norm_eq_abs]
    rw [abs_le]; constructor <;> linarith [hf x]
  have hbd : |h.ext (M • (1 : C(K, ℝ)) - f)| ≤ ‖M • (1 : C(K, ℝ)) - f‖ := by
    simpa [h.ext_zero] using h.ext_lip (M • (1 : C(K, ℝ)) - f) 0
  have h1 : h.ext 1 = 1 := by rw [h.ext_eq h.one_mem, h.one]
  -- `m_y(f) = M - m_y(M 1 - f) ≥ M - ‖M 1 - f‖ ≥ 0`
  have e : h.extLin f = M - h.extLin (M • (1 : C(K, ℝ)) - f) := by
    rw [map_sub, map_smul]
    change h.ext f = M - (M • h.ext 1 - h.ext f)
    rw [h1]; simp
  rw [e]
  change 0 ≤ M - h.ext (M • (1 : C(K, ℝ)) - f)
  linarith [(le_abs_self (h.ext (M • (1 : C(K, ℝ)) - f))).trans (hbd.trans hnorm)]

/-- 4 のまとめ：`m_y` は `C(K)` 上の正の線形汎関数で `m_y(1) = 1`，`D` 上では `φ` と一致する。 -/
private lemma exists_ext (h : ExtHyp D φ) :
    ∃ L : C(K, ℝ) →ₗ[ℝ] ℝ, (∀ f : C(K, ℝ), (∀ x, 0 ≤ f x) → 0 ≤ L f) ∧ L 1 = 1 ∧
      ∀ f ∈ D, L f = φ f :=
  ⟨h.extLin, h.extLin_pos, by change h.ext 1 = 1; rw [h.ext_eq h.one_mem, h.one],
    fun f hf => h.ext_eq hf⟩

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
private def NSet (π : Measure (K × Y)) [IsFiniteMeasure π] (D : Set C(K, ℝ)) : Set Y :=
  (⋃ f ∈ D, ⋃ g ∈ D, ⋃ a : ℚ, ⋃ b : ℚ,
      {y | lFun π ((a : ℝ) • f + (b : ℝ) • g) y ≠ a * lFun π f y + b * lFun π g y}) ∪
    {y | lFun π 1 y ≠ 1} ∪ ⋃ f ∈ D, {y | ‖f‖ < |lFun π f y|}

/-- 3：`N` は Borel 集合。 -/
private lemma NSet_measurable (π : Measure (K × Y)) [IsFiniteMeasure π] {D : Set C(K, ℝ)}
    (hD : D.Countable) : MeasurableSet (NSet π D) := by
  refine ((MeasurableSet.biUnion hD fun f _ => MeasurableSet.biUnion hD fun g _ =>
    MeasurableSet.iUnion fun a => MeasurableSet.iUnion fun b =>
      measurableSet_ne_real (lFun_measurable π _)
        (((lFun_measurable π f).const_mul _).add ((lFun_measurable π g).const_mul _))).union
    (measurableSet_ne_real (lFun_measurable π _) measurable_const)).union
    (MeasurableSet.biUnion hD fun f _ => ?_)
  exact (continuous_abs.measurable.comp (lFun_measurable π f)) measurableSet_Ioi

/-- 3：`ν(N) = 0`（2 より各例外集合は `ν`-零集合）。 -/
private lemma NSet_null (π : Measure (K × Y)) [IsFiniteMeasure π] {D : Set C(K, ℝ)}
    (hD : D.Countable) : Measure.map Prod.snd π (NSet π D) = 0 := by
  refine measure_union_null (measure_union_null ?_ ?_) ?_
  · refine (measure_biUnion_null_iff hD).2 fun f _ => (measure_biUnion_null_iff hD).2 fun g _ =>
      measure_iUnion_null fun a => measure_iUnion_null fun b => ?_
    exact ae_iff.1 (lFun_linear π f g a b)
  · exact ae_iff.1 (lFun_one π)
  · refine (measure_biUnion_null_iff hD).2 fun f _ => ?_
    have := ae_iff.1 (lFun_bound π f)
    simpa only [not_le] using this

/-- 4, 5：`y ∉ N` では `m_y` に Riesz–Markov–Kakutani の表現定理を適用して `λ_y` を得る。
`y ∈ N` では `λ_y := δ_{x₀}`。 -/
private lemma exists_lam (π : Measure (K × Y)) [IsFiniteMeasure π] {D : Set C(K, ℝ)}
    (hDd : Dense D) (hD1 : (1 : C(K, ℝ)) ∈ D)
    (hDlin : ∀ f ∈ D, ∀ g ∈ D, ∀ a b : ℚ, (a : ℝ) • f + (b : ℝ) • g ∈ D) (x₀ : K) (y : Y) :
    ∃ lam : Measure K, IsProbabilityMeasure lam ∧
      (y ∉ NSet π D → ∀ f ∈ D, ∫ x, f x ∂lam = lFun π f y) ∧
      (y ∈ NSet π D → lam = Measure.dirac x₀) := by
  by_cases hy : y ∈ NSet π D
  · exact ⟨Measure.dirac x₀, (dirac_spec x₀).1, fun h => absurd hy h, fun _ => rfl⟩
  · -- `y ∉ N` では (a)–(c) が `D` 上で同時に成り立つ
    have ha : ∀ f ∈ D, ∀ g ∈ D, ∀ a b : ℚ,
        lFun π ((a : ℝ) • f + (b : ℝ) • g) y = a * lFun π f y + b * lFun π g y := by
      intro f hf g hg a b
      by_contra hne
      exact hy (Or.inl (Or.inl (mem_biUnion hf (mem_biUnion hg
        (mem_iUnion.2 ⟨a, mem_iUnion.2 ⟨b, hne⟩⟩)))))
    have hb : lFun π 1 y = 1 := by
      by_contra hne
      exact hy (Or.inl (Or.inr hne))
    have hc : ∀ f ∈ D, |lFun π f y| ≤ ‖f‖ := by
      intro f hf
      by_contra hne
      exact hy (Or.inr (mem_biUnion hf (not_le.1 hne)))
    -- 4：`m_y` の `C(K)` 全体への拡張
    obtain ⟨L, hLpos, hL1, hLD⟩ :=
      ExtHyp.exists_ext (D := D) (φ := fun f => lFun π f y) ⟨hDd, hD1, hDlin, ha, hb, hc⟩
    -- 5：Riesz–Markov–Kakutani の表現定理
    obtain ⟨lam, ⟨hlam, hlamL⟩, -⟩ := riesz_markov_kakutani L hLpos hL1
    exact ⟨lam, hlam, fun _ f hf => by rw [← hlamL, hLD f hf], fun h => absurd h hy⟩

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

/-- 6：`f ∈ D` での可測性と積分公式から，一様近似によりすべての `f ∈ C(K)` へ延長する。 -/
private lemma step6 (π : Measure (K × Y)) [IsFiniteMeasure π] (lam : Y → Measure K)
    (hlam : ∀ y, IsProbabilityMeasure (lam y)) {D : Set C(K, ℝ)} (hDd : Dense D)
    (hD : ∀ f ∈ D, Measurable (fun y => ∫ x, f x ∂lam y) ∧ ∀ B, MeasurableSet B →
      ∫ y in B, (∫ x, f x ∂lam y) ∂(Measure.map Prod.snd π) = ∫ z in univ ×ˢ B, f z.1 ∂π)
    (f : C(K, ℝ)) :
    Measurable (fun y => ∫ x, f x ∂lam y) ∧ ∀ B, MeasurableSet B →
      ∫ y in B, (∫ x, f x ∂lam y) ∂(Measure.map Prod.snd π) = ∫ z in univ ×ˢ B, f z.1 ∂π := by
  -- `f_k ∈ D`，`‖f_k - f‖ → 0`
  have hex : ∀ k : ℕ, ∃ g ∈ D, dist f g < 1 / ((k : ℝ) + 1) :=
    fun k => hDd.exists_dist_lt f Nat.one_div_pos_of_nat
  choose s hsD hsd using hex
  have hs : Tendsto (fun k => ‖s k - f‖) atTop (𝓝 0) := by
    refine squeeze_zero (fun _ => norm_nonneg _) (fun k => ?_)
      tendsto_one_div_add_atTop_nhds_zero_nat
    rw [← dist_eq_norm, dist_comm]; exact (hsd k).le
  -- すべての `y` で `|∫ f_k dλ_y - ∫ f dλ_y| ≤ ‖f_k - f‖`（`λ_y(K) = 1`）
  have hbd : ∀ y k, |∫ x, s k x ∂lam y - ∫ x, f x ∂lam y| ≤ ‖s k - f‖ * 1 := by
    intro y k
    rw [mul_one, ← integral_sub (integrable_cont _ _) (integrable_cont _ _)]
    exact abs_integral_le (lam y) (s k - f)
  have hpt : ∀ y, Tendsto (fun k => ∫ x, s k x ∂lam y) atTop (𝓝 (∫ x, f x ∂lam y)) :=
    fun y => tendsto_of_abs_sub_le hs (hbd y)
  -- 可測関数の各点極限として Borel 可測
  have hmeas : Measurable (fun y => ∫ x, f x ∂lam y) :=
    measurable_of_tendsto_metrizable (fun k => (hD (s k) (hsD k)).1) (tendsto_pi_nhds.2 hpt)
  refine ⟨hmeas, fun B hB => ?_⟩
  set ν := Measure.map Prod.snd π
  have hint : ∀ g : C(K, ℝ), Measurable (fun y => ∫ x, g x ∂lam y) →
      Integrable (fun y => ∫ x, g x ∂lam y) (ν.restrict B) := fun g hg =>
    Integrable.of_bound hg.aestronglyMeasurable ‖g‖
      (Filter.Eventually.of_forall fun y => by rw [Real.norm_eq_abs]; exact abs_integral_le _ g)
  -- `|∫_B (∫ (f_k - f) dλ_y) dν| ≤ ‖f_k - f‖ ν(B)`
  have h1 : Tendsto (fun k => ∫ y in B, (∫ x, s k x ∂lam y) ∂ν) atTop
      (𝓝 (∫ y in B, (∫ x, f x ∂lam y) ∂ν)) := by
    refine tendsto_of_abs_sub_le (c := ν.real B) hs fun k => ?_
    rw [← integral_sub (hint _ (hD (s k) (hsD k)).1) (hint _ hmeas), ← Real.norm_eq_abs]
    exact norm_setIntegral_le_of_norm_le_const (measure_lt_top _ _) fun y _ => by
      rw [Real.norm_eq_abs, ← mul_one ‖s k - f‖]; exact hbd y k
  -- `|∫_{K×B} (f_k(x) - f(x)) dπ| ≤ ‖f_k - f‖ ν(B)`
  have h2 : Tendsto (fun k => ∫ z in univ ×ˢ B, s k z.1 ∂π) atTop
      (𝓝 (∫ z in univ ×ˢ B, f z.1 ∂π)) := by
    refine tendsto_of_abs_sub_le (c := π.real (univ ×ˢ B)) hs fun k => ?_
    rw [← integral_sub (integrable_comp_fst _ _) (integrable_comp_fst _ _), ← Real.norm_eq_abs]
    exact norm_setIntegral_le_of_norm_le_const (measure_lt_top _ _) fun z _ => by
      have := (s k - f).norm_coe_le_norm z.1
      simpa using this
  exact tendsto_nhds_unique h1 (h2.congr fun k => ((hD (s k) (hsD k)).2 B hB).symm)

/-- 7：空でない閉集合 `A` について，`u_n(x) := max{1 - n d(x,A), 0}` と有界収束定理により，
`y ↦ λ_y(A)` の可測性と `π(A × B) = ∫_B λ_y(A) dν(y)` を得る。 -/
private lemma step7_closed (π : Measure (K × Y)) [IsFiniteMeasure π] (lam : Y → Measure K)
    (hlam : ∀ y, IsProbabilityMeasure (lam y))
    (h6 : ∀ f : C(K, ℝ), Measurable (fun y => ∫ x, f x ∂lam y) ∧ ∀ B, MeasurableSet B →
      ∫ y in B, (∫ x, f x ∂lam y) ∂(Measure.map Prod.snd π) = ∫ z in univ ×ˢ B, f z.1 ∂π)
    {A : Set K} (hA : IsClosed A) :
    Measurable (fun y => lam y A) ∧ ∀ B, MeasurableSet B →
      π (A ×ˢ B) = ∫⁻ y in B, lam y A ∂(Measure.map Prod.snd π) := by
  set ν := Measure.map Prod.snd π
  -- `A = ∅` では明らか
  rcases A.eq_empty_or_nonempty with rfl | hne
  · exact ⟨by simp only [measure_empty]; exact measurable_const, fun B _ => by simp⟩
  obtain ⟨hcont, hbd01, -, hlim⟩ := closed_approx hne hA
  let u : ℕ → C(K, ℝ) := fun n => ⟨fun x => max (1 - n * distToSet x A) 0, hcont n⟩
  have hu : ∀ n x, |u n x| ≤ 1 := fun n x => by
    change |max (1 - n * distToSet x A) 0| ≤ 1
    exact abs_le.2 ⟨by linarith [(hbd01 n x).1], (hbd01 n x).2⟩
  -- `λ_y(K) = 1` なので有界収束定理から `∫ u_n dλ_y → λ_y(A)`
  have hpt : ∀ y, Tendsto (fun n => ∫ x, u n x ∂lam y) atTop (𝓝 (lam y A).toReal) := by
    intro y
    rw [← integral_indicatorOne (lam y) hA.measurableSet]
    exact (bounded_convergence (lam y) (fun n x => u n x) (indicatorOne A)
      (fun n => (u n).continuous.measurable) hlim 1 hu).2
  have hmR : Measurable (fun y => (lam y A).toReal) :=
    measurable_of_tendsto_metrizable (fun n => (h6 (u n)).1) (tendsto_pi_nhds.2 hpt)
  have hm : Measurable (fun y => lam y A) := by
    have e : (fun y => lam y A) = fun y => ENNReal.ofReal ((lam y A).toReal) :=
      funext fun y => (ENNReal.ofReal_toReal (measure_ne_top _ _)).symm
    rw [e]; exact hmR.ennreal_ofReal
  refine ⟨hm, fun B hB => ?_⟩
  -- 6 の積分公式に `f = u_n` を代入し，両辺で有界収束定理を適用する
  have hL : Tendsto (fun n => ∫ y in B, (∫ x, u n x ∂lam y) ∂ν) atTop
      (𝓝 (∫ y in B, (lam y A).toReal ∂ν)) :=
    (bounded_convergence (ν.restrict B) (fun n y => ∫ x, u n x ∂lam y) _
      (fun n => (h6 (u n)).1) hpt 1 fun n y => by
        have := norm_integral_le_of_norm_le_const (μ := lam y) (C := 1)
          (Filter.Eventually.of_forall fun x => by rw [Real.norm_eq_abs]; exact hu n x)
        simpa using this).2
  have hR : Tendsto (fun n => ∫ z in univ ×ˢ B, u n z.1 ∂π) atTop
      (𝓝 (∫ z in univ ×ˢ B, indicatorOne A z.1 ∂π)) :=
    (bounded_convergence (π.restrict (univ ×ˢ B)) (fun n z => u n z.1) _
      (fun n => (u n).continuous.measurable.comp measurable_fst) (fun z => hlim z.1) 1
      fun n z => hu n z.1).2
  have heq := tendsto_nhds_unique hL (hR.congr fun n => ((h6 (u n)).2 B hB).symm)
  -- 左辺と右辺の計算
  have hind : ∫ z in univ ×ˢ B, indicatorOne A z.1 ∂π = (π (A ×ˢ B)).toReal := by
    have e : (fun z : K × Y => indicatorOne A z.1) = (A ×ˢ (univ : Set Y)).indicator 1 := by
      funext z
      by_cases hz : z.1 ∈ A <;> simp [indicatorOne, Set.indicator, hz]
    rw [e, integral_indicator_one (hA.measurableSet.prod MeasurableSet.univ), Measure.real,
      Measure.restrict_apply (hA.measurableSet.prod MeasurableSet.univ), prod_inter_prod]
    simp
  have hfin : ∫⁻ y in B, lam y A ∂ν ≠ ∞ := by
    refine ((lintegral_mono fun y => prob_le_one).trans_lt ?_).ne
    simp [measure_lt_top]
  have hlint : ∫ y in B, (lam y A).toReal ∂ν = (∫⁻ y in B, lam y A ∂ν).toReal :=
    integral_toReal hm.aemeasurable (Filter.Eventually.of_forall fun y => measure_lt_top _ _)
  rw [hlint, hind] at heq
  exact ((ENNReal.toReal_eq_toReal_iff' hfin (measure_ne_top _ _)).1 heq).symm

/-- 7：可測性と積分公式をみたす `A ∈ Borel(K)` の全体 `𝒢` は λ-系であり，閉集合の π-系を含むので，
Dynkin の定理により `Borel(K) ⊂ 𝒢`。 -/
private lemma step7_dynkin (π : Measure (K × Y)) [IsFiniteMeasure π] (lam : Y → Measure K)
    (hlam : ∀ y, IsProbabilityMeasure (lam y))
    (hcl : ∀ A : Set K, IsClosed A → Measurable (fun y => lam y A) ∧ ∀ B, MeasurableSet B →
      π (A ×ˢ B) = ∫⁻ y in B, lam y A ∂(Measure.map Prod.snd π)) :
    ∀ A : Set K, MeasurableSet A → Measurable (fun y => lam y A) ∧ ∀ B, MeasurableSet B →
      π (A ×ˢ B) = ∫⁻ y in B, lam y A ∂(Measure.map Prod.snd π) := by
  set ν := Measure.map Prod.snd π
  let G : Set (Set K) := {A | MeasurableSet A ∧ Measurable (fun y => lam y A) ∧
    ∀ B, MeasurableSet B → π (A ×ˢ B) = ∫⁻ y in B, lam y A ∂ν}
  have hG : IsLambdaSystem G := by
    refine ⟨?_, ?_, ?_⟩
    · -- `λ_y(K) = 1` と `π(K × B) = ν(B)` より `K ∈ 𝒢`
      refine ⟨MeasurableSet.univ, by simp only [measure_univ]; exact measurable_const,
        fun B hB => ?_⟩
      simp only [measure_univ, lintegral_const, one_mul, Measure.restrict_apply_univ]
      rw [map_snd_apply π hB]
    · -- `λ_y(K ∖ A) = 1 - λ_y(A)`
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
          rw [map_snd_apply π hB]
        · refine ((lintegral_mono fun y => prob_le_one).trans_lt ?_).ne
          simp [measure_lt_top]
    · -- 互いに素な `A_n ∈ 𝒢` の合併：可算加法性と単調収束定理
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
  -- 閉集合の族 `ℱ` は π-系
  have hF : IsPiSystemTex {A : Set K | IsClosed A} :=
    ⟨⟨univ, isClosed_univ⟩, fun A hA B hB => IsClosed.inter hA hB⟩
  have hFG : {A : Set K | IsClosed A} ⊆ G := fun A hA =>
    ⟨IsClosed.measurableSet hA, hcl A hA⟩
  -- `σ(ℱ) = Borel(K)`
  have hgen : (inferInstance : MeasurableSpace K) =
      MeasurableSpace.generateFrom {A : Set K | IsClosed A} :=
    BorelSpace.measurable_eq.trans borel_eq_generateFrom_isClosed
  intro A hA
  have hAG : A ∈ G := pi_lambda _ G hF hG hFG A (by rw [← hgen]; exact hA)
  exact hAG.2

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
  /- 1. Radon–Nikodym の定理による l_f の構成 -/
  obtain ⟨l, _hl⟩ : ∃ l : C(K, ℝ) → Y → ℝ, l = lFun π := ⟨_, rfl⟩
  have l_measurable : ∀ f, Measurable (l f) := by subst _hl; exact lFun_measurable π
  have l_formula : ∀ f B, MeasurableSet B →
      ∫ y in B, l f y ∂ν = ∫ z in univ ×ˢ B, f z.1 ∂π := by
    subst _hl _hνeq; exact fun f B hB => setIntegral_lFun π f hB
  /- 2. f ↦ l_f の性質 -/
  have l_linear : ∀ (f g : C(K, ℝ)) (a b : ℝ),
      l (a • f + b • g) =ᵐ[ν] fun y => a * l f y + b * l g y := by
    subst _hl _hνeq; exact lFun_linear π
  have l_one : l 1 =ᵐ[ν] fun _ => (1 : ℝ) := by subst _hl _hνeq; exact lFun_one π
  have l_bound : ∀ f : C(K, ℝ), ∀ᵐ y ∂ν, |l f y| ≤ ‖f‖ := by subst _hl _hνeq; exact lFun_bound π
  /- 3. 可算稠密集合と共通の零集合 -/
  obtain ⟨-, D, hDc, hDd, hD1, hDlin⟩ := ck_separable (K := K)
  obtain ⟨N, _hN⟩ : ∃ N : Set Y, N = NSet π D := ⟨_, rfl⟩
  have N_measurable : MeasurableSet N := by subst _hN; exact NSet_measurable π hDc
  have N_null : ν N = 0 := by subst _hN _hνeq; exact NSet_null π hDc
  /- 4, 5. y ∉ N では Riesz–Markov–Kakutani の表現定理で λ_y，y ∈ N では λ_y := δ_{x₀} -/
  obtain ⟨x₀⟩ : Nonempty K := inferInstance
  have choice : ∀ y, ∃ m : Measure K, IsProbabilityMeasure m ∧
      (y ∉ N → ∀ f ∈ D, ∫ x, f x ∂m = l f y) ∧ (y ∈ N → m = Measure.dirac x₀) := by
    subst _hl _hN; exact exists_lam π hDd hD1 hDlin x₀
  obtain ⟨lam, hlamP, hlamD, hlamN⟩ : ∃ lam : Y → Measure K, (∀ y, IsProbabilityMeasure (lam y)) ∧
      (∀ y, y ∉ N → ∀ f ∈ D, ∫ x, f x ∂lam y = l f y) ∧ (∀ y, y ∈ N → lam y = Measure.dirac x₀) :=
    ⟨fun y => (choice y).choose, fun y => (choice y).choose_spec.1,
      fun y => (choice y).choose_spec.2.1, fun y => (choice y).choose_spec.2.2⟩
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
    subst _hνeq; exact step6 π lam hlamP hDd h6D
  /- 7. 閉集合と Borel 集合への拡張 -/
  have closed_case : ∀ A : Set K, IsClosed A → Measurable (fun y => lam y A) ∧
      ∀ B, MeasurableSet B → π (A ×ˢ B) = ∫⁻ y in B, lam y A ∂ν := by
    subst _hνeq; exact fun A hA => step7_closed π lam hlamP h6 hA
  have borel_case : ∀ A : Set K, MeasurableSet A → Measurable (fun y => lam y A) ∧
      ∀ B, MeasurableSet B → π (A ×ˢ B) = ∫⁻ y in B, lam y A ∂ν := by
    subst _hνeq; exact step7_dynkin π lam hlamP closed_case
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
    (hK : IsCompact K') (hE : MeasurableSet E) (hEK : E ⊆ K') (x₀ : X) :
    ∃ lamn : Y → Measure X, (∀ y, IsProbabilityMeasure (lamn y)) ∧
      (∀ A, MeasurableSet A → Measurable (fun y => lamn y A)) ∧
      ∀ A B, MeasurableSet A → MeasurableSet B →
        π ((A ∩ E) ×ˢ B) = ∫⁻ y in B, lamn y A ∂(Measure.map Prod.snd (π.restrict (E ×ˢ univ))) := by
  set νE := Measure.map Prod.snd (π.restrict (E ×ˢ univ)) with hνE
  have hνE_apply : ∀ B, MeasurableSet B → νE B = π (E ×ˢ B) := fun B hB => by
    rw [hνE, Measure.map_apply measurable_snd hB, Measure.restrict_apply (measurable_snd hB),
      ← univ_prod, prod_inter_prod]
    simp
  by_cases h0 : π (E ×ˢ univ) = 0
  · -- `ν_n = 0` の場合：`λ^{(n)}_y := δ_{x₀}` とすれば両辺 `0`
    have hνE0 : νE = 0 := by
      ext B hB
      rw [hνE_apply B hB, FunLike.coe_zero, Pi.zero_apply]
      exact measure_mono_null (prod_mono le_rfl (subset_univ _)) h0
    refine ⟨fun _ => Measure.dirac x₀, fun _ => (dirac_spec x₀).1, fun A _ => measurable_const,
      fun A B hA hB => ?_⟩
    rw [hνE0]
    simp only [Measure.restrict_zero, lintegral_zero_measure]
    exact measure_mono_null (prod_mono inter_subset_right (subset_univ _)) h0
  -- `ν_n ≠ 0` の場合：`E_n` は空でなく，したがって `K_n ⊇ E_n` も空でない
  have hEne : E.Nonempty := by
    by_contra hne
    rw [not_nonempty_iff_eq_empty] at hne
    exact h0 (by simp [hne])
  obtain ⟨x₁, hx₁⟩ := hEne
  have hKc : IsClosed K' := hK.isClosed
  have : CompactSpace K' := isCompact_iff_compactSpace.1 hK
  have : Nonempty K' := ⟨⟨x₁, hEK hx₁⟩⟩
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
    have hnull : π (Prod.fst ⁻¹' (⋃ n, K n))ᶜ = 0 := by
      rw [← preimage_compl, ← prod_univ,
        ← hμ _ (MeasurableSet.iUnion fun n => (hKc n).isClosed.measurableSet).compl]
      exact hKnull
    rw [← measure_inter_conull hnull, ← measure_iUnion]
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
  have pieces : ∀ n, ∃ m : Y → Measure X, (∀ y, IsProbabilityMeasure (m y)) ∧
      (∀ A, MeasurableSet A → Measurable (fun y => m y A)) ∧
      ∀ A B, MeasurableSet A → MeasurableSet B → π ((A ∩ E n) ×ˢ B) = ∫⁻ y in B, m y A ∂(νs n) :=
    fun n => by subst _hνs; exact step2_piece π (hKc (n + 1)) (hEm n) sdiff_subset x₀
  obtain ⟨lamn, hlamn, hlamnm, hlamnf⟩ : ∃ lamn : ℕ → Y → Measure X,
      (∀ n y, IsProbabilityMeasure (lamn n y)) ∧
      (∀ n A, MeasurableSet A → Measurable (fun y => lamn n y A)) ∧
      ∀ n A B, MeasurableSet A → MeasurableSet B →
        π ((A ∩ E n) ×ˢ B) = ∫⁻ y in B, lamn n y A ∂(νs n) :=
    ⟨fun n => (pieces n).choose, fun n => (pieces n).choose_spec.1,
      fun n => (pieces n).choose_spec.2.1, fun n => (pieces n).choose_spec.2.2⟩
  /- 3. 重みを付けて足し合わせる -/
  have hdens : ∀ n, ∃ g : Y → ℝ, Measurable g ∧ (∀ y, 0 ≤ g y) ∧
      ∀ B, MeasurableSet B → νs n B = ∫⁻ y in B, ENNReal.ofReal (g y) ∂ν := by
    intro n
    have : IsFiniteMeasure (νs n) := ⟨by
      rw [hνs_apply n univ MeasurableSet.univ]; exact measure_lt_top _ _⟩
    obtain ⟨g, hm, h0, -, hB, -⟩ := radon_nikodym ν (νs n) fun B hB hB0 => by
      rw [hνs_apply n B hB]
      rw [hν B hB] at hB0
      exact measure_mono_null (prod_mono (subset_univ _) le_rfl) hB0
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
  have _hst : (fun y => (s y).toReal) =ᵐ[ν] fun _ => (1 : ℝ) := by
    refine ae_eq_of_setIntegral_eq ν _ _ hsm.ennreal_toReal measurable_const ?_
      (integrable_const _) fun B hB => ?_
    · refine integrable_toReal_of_lintegral_ne_top hsm.aemeasurable ?_
      have := hsB univ MeasurableSet.univ
      rw [Measure.restrict_univ] at this
      rw [this]; exact measure_ne_top _ _
    · rw [integral_toReal hsm.aemeasurable (ae_restrict_of_ae hsfin), hsB B hB]
      simp [Measure.real]
  have hs1 : ∀ᵐ y ∂ν, s y = 1 := by
    filter_upwards [hsfin, _hst] with y hy1 hy2
    rw [← ENNReal.ofReal_toReal hy1.ne, hy2, ENNReal.ofReal_one]
  let N : Set Y := {y | s y ≠ 1}
  have hNm : MeasurableSet N := (hsm (measurableSet_singleton 1)).compl
  have hN0 : ν N = 0 := ae_iff.1 hs1
  let lam : Y → Measure X := fun y =>
    if y ∈ N then Measure.dirac x₀ else Measure.sum fun n => ENNReal.ofReal (h n y) • lamn n y
  have hlam_apply : ∀ y, y ∉ N → ∀ A, MeasurableSet A →
      lam y A = ∑' n, ENNReal.ofReal (h n y) * lamn n y A := fun y hy A hA => by
    simp only [lam, hy, ↓reduceIte, Measure.sum_apply _ hA, FunLike.coe_smul, Pi.smul_apply, smul_eq_mul]
  have lam_prob : ∀ y, IsProbabilityMeasure (lam y) := fun y => by
    by_cases hy : y ∈ N
    · simp only [lam, hy, ↓reduceIte]; exact (dirac_spec x₀).1
    · refine ⟨?_⟩
      rw [hlam_apply y hy univ MeasurableSet.univ]
      simp only [measure_univ, mul_one]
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
      π (A ×ˢ B) = ∫⁻ y in B, lam y A ∂ν := fun A B hA hB => by
    have hae : ∀ᵐ y ∂ν.restrict B, lam y A = ∑' n, lamn n y A * ENNReal.ofReal (h n y) := by
      refine ae_restrict_of_ae ((measure_eq_zero_iff_ae_notMem.1 hN0).mono fun y hy => ?_)
      rw [hlam_apply y hy A hA]
      exact tsum_congr fun n => mul_comm _ _
    have hmeas : ∀ n, AEMeasurable (fun y => lamn n y A * ENNReal.ofReal (h n y)) (ν.restrict B) :=
      fun n => ((hlamnm n A hA).mul (hhm n).ennreal_ofReal).aemeasurable
    rw [lintegral_congr_ae hae, lintegral_tsum hmeas, hsplit A B hA hB]
    refine tsum_congr fun n => ?_
    rw [hlamnf n A B hA hB]
    have hdi := density_integral ν (νs n) (h n) (hhm n) (hh0 n) (hhB n)
      (B.indicator fun y => lamn n y A) ((hlamnm n A hA).indicator hB)
    rw [lintegral_indicator hB] at hdi
    rw [hdi, ← lintegral_indicator hB]
    congr 1
    funext y
    by_cases hy : y ∈ B <;> simp [hy]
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
