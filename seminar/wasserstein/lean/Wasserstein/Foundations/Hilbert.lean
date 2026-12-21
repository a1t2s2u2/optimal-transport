import Wasserstein.Foundations.Inequalities

/-!
# 付録：Radon–Nikodym の証明に用いる Hilbert 空間（tex: §Radon--Nikodym の証明に用いる Hilbert 空間）

**[tex: def:rn-hilbert-space]** 実 Hilbert 空間は Mathlib の
`[NormedAddCommGroup H] [InnerProductSpace ℝ H] [CompleteSpace H]` で表す
（ノルムは `‖u‖ = (u,u)^{1/2}`，距離は `‖u - v‖`）。
有界線形汎関数は，線形写像 `L : H →ₗ[ℝ] ℝ` と定数 `C ≥ 0` で `|L u| ≤ C‖u‖` となるものとして書く。

**[tex: rem:rn-l2-notation]** `L²(π)` は Mathlib の `Lp ℝ 2 π`（`π`-a.e. で等しい関数を同一視した空間）で表す。
-/

open MeasureTheory Set Filter Topology
open scoped ENNReal NNReal InnerProductSpace

namespace Wasserstein

/-- **[tex: def:rn-hilbert-space]** 有界線形汎関数。 -/
def IsBoundedFunctional {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    (L : H →ₗ[ℝ] ℝ) : Prop :=
  ∃ C : ℝ, 0 ≤ C ∧ ∀ u, |L u| ≤ C * ‖u‖

/-- **[tex: def:rn-hilbert-space] の内積**：第1変数について線形で，対称・非負・非退化な写像
（対称性から第2変数についても線形）。 -/
def IsInnerProductTex {H : Type*} [AddCommGroup H] [Module ℝ H] (ip : H × H → ℝ) : Prop :=
  (∀ (a b : ℝ) (u v w : H), ip (a • u + b • v, w) = a * ip (u, w) + b * ip (v, w)) ∧
  (∀ u v, ip (u, v) = ip (v, u)) ∧ (∀ u, 0 ≤ ip (u, u)) ∧ ∀ u, ip (u, u) = 0 ↔ u = 0

/-- **[tex: def:rn-hilbert-space]** Mathlib の実内積空間の内積は tex の内積で，
ノルムは `‖u‖² = (u,u)`，距離は `d(u,v) = ‖u - v‖`。 -/
theorem inner_spec {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H] :
    IsInnerProductTex (fun z : H × H => ⟪z.1, z.2⟫_ℝ) ∧ (∀ u : H, ‖u‖ ^ 2 = ⟪u, u⟫_ℝ) ∧
    ∀ u v : H, dist u v = ‖u - v‖ := by
  refine ⟨⟨fun a b u v w => ?_, fun u v => real_inner_comm v u, fun u => real_inner_self_nonneg,
    fun u => inner_self_eq_zero⟩, fun u => (real_inner_self_eq_norm_sq u).symm,
    fun u v => dist_eq_norm u v⟩
  simp only [inner_add_left, real_inner_smul_left]

/-- **[tex: def:rn-hilbert-space]** 有界線形汎関数は連続。 -/
theorem bounded_continuous {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    (L : H →ₗ[ℝ] ℝ) (hL : IsBoundedFunctional L) : Continuous L := by
  obtain ⟨C, -, h⟩ := hL
  exact AddMonoidHomClass.continuous_of_bound L C fun u => by simpa [Real.norm_eq_abs] using h u

-- 幾何級数の末尾：∑_{j<m} 2^{-(N+j+1)} ≤ 2^{-N}
private lemma geom_tail_le (N m : ℕ) :
    ∑ j ∈ Finset.range m, (2⁻¹ : ℝ≥0∞) ^ (N + j + 1) ≤ (2⁻¹ : ℝ≥0∞) ^ N := by
  calc ∑ j ∈ Finset.range m, (2⁻¹ : ℝ≥0∞) ^ (N + j + 1)
      ≤ ∑' j, (2⁻¹ : ℝ≥0∞) ^ (N + j + 1) := ENNReal.sum_le_tsum _
    _ = (2⁻¹ : ℝ≥0∞) ^ N * 2⁻¹ * ∑' j, (2⁻¹ : ℝ≥0∞) ^ j := by
        rw [← ENNReal.tsum_mul_left]; congr 1; ext j; ring
    _ = (2⁻¹ : ℝ≥0∞) ^ N := by
        rw [ENNReal.tsum_geometric, ENNReal.one_sub_inv_two, inv_inv, mul_assoc,
          ENNReal.inv_mul_cancel (by norm_num) (by norm_num), mul_one]

/-- 補題 rn-l2-complete の証明の中心部（Minkowski + 単調収束定理）：
`‖f_{k+1} - f_k‖_{L²} ≤ 2^{-(k+1)}` ならば，級数の末尾
`T_N := ∑_{j≥0} |f_{N+j+1} - f_{N+j}|` は `‖T_N‖_{L²} ≤ 2^{-N}` をみたす。 -/
theorem l2_tail_bound {X : Type*} [MeasurableSpace X] (π : Measure X)
    (f : ℕ → X → ℝ) (hf : ∀ k, Measurable (f k))
    (hD : ∀ k, eLpNorm (f (k + 1) - f k) 2 π ≤ (2⁻¹ : ℝ≥0∞) ^ (k + 1)) (N : ℕ) :
    eLpNorm (fun x => ∑' j, ‖f (N + j + 1) x - f (N + j) x‖ₑ) 2 π ≤ (2⁻¹ : ℝ≥0∞) ^ N := by
  -- 部分和 S_m := ∑_{j<m} |f_{N+j+1} - f_{N+j}|
  let S : ℕ → X → ℝ≥0∞ := fun m x => ∑ j ∈ Finset.range m, ‖f (N + j + 1) x - f (N + j) x‖ₑ
  have _hDm : ∀ j, Measurable fun x => ‖f (N + j + 1) x - f (N + j) x‖ₑ :=
    fun j => ((hf _).sub (hf _)).eNorm
  have _hSm : ∀ m, Measurable (S m) := fun m => Finset.measurable_sum _ (fun j _ => _hDm j)
  -- Minkowski の不等式より ‖S_m‖_{L²} ≤ ∑_{j<m} 2^{-(N+j+1)} ≤ 2^{-N}
  have hSbound : ∀ m, eLpNorm (S m) 2 π ≤ (2⁻¹ : ℝ≥0∞) ^ N := by
    intro m
    have hfun : S m = ∑ j ∈ Finset.range m, fun x => ‖f (N + j + 1) x - f (N + j) x‖ₑ := by
      ext x; simp [S, Finset.sum_apply]
    rw [hfun]
    refine (eLpNorm_sum_le (by norm_num)).trans ?_
    refine (Finset.sum_le_sum fun j _ => ?_).trans (geom_tail_le N m)
    have := eLpNorm_eNorm (μ := π) (p := 2) (f (N + j + 1) - f (N + j))
      ((hf _).sub (hf _)).aestronglyMeasurable
    simp only [Pi.sub_apply] at this
    rw [this]
    exact hD (N + j)
  -- 単調収束定理：S_m² ↑ T_N² なので ∫ S_m² → ∫ T_N²
  have hlim : ∀ x, Tendsto (fun m => S m x) atTop
      (𝓝 (∑' j, ‖f (N + j + 1) x - f (N + j) x‖ₑ)) := fun x => ENNReal.tendsto_nat_tsum _
  have hmct : Tendsto (fun m => ∫⁻ x, S m x ^ (2:ℝ) ∂π) atTop
      (𝓝 (∫⁻ x, (∑' j, ‖f (N + j + 1) x - f (N + j) x‖ₑ) ^ (2:ℝ) ∂π)) := by
    refine lintegral_tendsto_of_tendsto_of_monotone
      (fun m => ((_hSm m).pow_const _).aemeasurable) ?_ ?_
    · refine Eventually.of_forall fun x m m' hmm' => ?_
      exact ENNReal.rpow_le_rpow
        (Finset.sum_le_sum_of_subset (Finset.range_subset_range.2 hmm')) (by norm_num)
    · exact Eventually.of_forall fun x =>
        (ENNReal.continuous_rpow_const.tendsto _).comp (hlim x)
  have _hT : Measurable fun x => ∑' j, ‖f (N + j + 1) x - f (N + j) x‖ₑ := Measurable.tsum _hDm
  rw [eLpNorm_eq_lintegral_rpow_eNorm_toReal (by norm_num) (by norm_num) _hT.aestronglyMeasurable]
  simp only [ENNReal.toReal_ofNat, eNorm_eq_self]
  have _hlim2 := ((ENNReal.continuous_rpow_const (y := 1 / (2:ℝ))).tendsto _).comp hmct
  refine le_of_tendsto' _hlim2 fun m => ?_
  have := hSbound m
  rw [eLpNorm_eq_lintegral_rpow_eNorm_toReal (by norm_num) (by norm_num)
    (_hSm m).aestronglyMeasurable] at this
  simp only [ENNReal.toReal_ofNat, eNorm_eq_self] at this
  exact this

/-- 補題 rn-l2-complete の証明（部分列の収束）：`‖g_{k+1} - g_k‖ ≤ 2^{-(k+1)}` をみたす
`L²(π)` の列は収束する。 -/
theorem l2_fast_tendsto {X : Type*} [MeasurableSpace X] (π : Measure X)
    (G : ℕ → Lp ℝ 2 π) (hG : ∀ k, ‖G (k + 1) - G k‖ ≤ (1 / 2 : ℝ) ^ (k + 1)) :
    ∃ g : Lp ℝ 2 π, Tendsto G atTop (𝓝 g) := by
  -- 各項の可測な代表元 f k を選ぶ
  obtain ⟨f, hfm, hfe⟩ : ∃ f : ℕ → X → ℝ, (∀ k, Measurable (f k)) ∧
      ∀ k, (G k : X → ℝ) =ᵐ[π] f k :=
    ⟨fun k => (Lp.aestronglyMeasurable (G k)).mk (G k),
      fun k => (Lp.aestronglyMeasurable (G k)).stronglyMeasurable_mk.measurable,
      fun k => (Lp.aestronglyMeasurable (G k)).ae_eq_mk⟩
  have _hhalf : ENNReal.ofReal (1 / 2 : ℝ) = 2⁻¹ := by
    rw [one_div, ENNReal.ofReal_inv_of_pos (by norm_num), ENNReal.ofReal_ofNat]
  -- ‖f_{k+1} - f_k‖_{L²} ≤ 2^{-(k+1)}
  have hD : ∀ k, eLpNorm (f (k + 1) - f k) 2 π ≤ (2⁻¹ : ℝ≥0∞) ^ (k + 1) := by
    intro k
    have h1 : eLpNorm (f (k + 1) - f k) 2 π = eLpNorm (⇑(G (k + 1) - G k)) 2 π :=
      eLpNorm_congr_ae (((hfe _).sub (hfe _)).symm.trans (Lp.coeFn_sub _ _).symm)
    rw [h1, ← ENNReal.ofReal_toReal (Lp.eLpNorm_ne_top _), ← Lp.norm_def, ← _hhalf,
      ← ENNReal.ofReal_pow (by norm_num)]
    exact ENNReal.ofReal_le_ofReal (hG k)
  -- T N := ∑_{j≥0} |f_{N+j+1} - f_{N+j}|，S := T 0 = lim S_m
  let T : ℕ → X → ℝ≥0∞ := fun N x => ∑' j, ‖f (N + j + 1) x - f (N + j) x‖ₑ
  have hTb : ∀ N, eLpNorm (T N) 2 π ≤ (2⁻¹ : ℝ≥0∞) ^ N := l2_tail_bound π f hfm hD
  have _hTm : ∀ N, Measurable (T N) := fun N =>
    Measurable.tsum fun j => ((hfm _).sub (hfm _)).eNorm
  -- ∫ S² ≤ 1 より S < ∞ が π-a.e.
  have hSfin : ∀ᵐ x ∂π, T 0 x < ∞ := by
    have h1 : eLpNorm (T 0) 2 π < ∞ := (hTb 0).trans_lt (by simp)
    rw [eLpNorm_eq_lintegral_rpow_eNorm_toReal (by norm_num) (by norm_num)
      (_hTm 0).aestronglyMeasurable] at h1
    simp only [ENNReal.toReal_ofNat, eNorm_eq_self] at h1
    have h2 : ∫⁻ x, T 0 x ^ (2:ℝ) ∂π ≠ ∞ := by
      intro h; rw [h] at h1; simp at h1
    filter_upwards [ae_lt_top ((_hTm 0).pow_const _) h2] with x hx
    exact (ENNReal.rpow_lt_top_iff_of_pos (by norm_num)).1 hx
  -- {S < ∞} 上で級数は絶対収束する
  have hsum : ∀ x, T 0 x < ∞ → Summable fun k => f (k + 1) x - f k x := by
    intro x hx
    have h1 : (∑' k, (‖f (k + 1) x - f k x‖₊ : ℝ≥0∞)) ≠ ∞ := by
      have : T 0 x = ∑' k, (‖f (k + 1) x - f k x‖₊ : ℝ≥0∞) := by
        show (∑' j, ‖f (0 + j + 1) x - f (0 + j) x‖ₑ) = _
        exact tsum_congr fun k => by rw [zero_add, eNorm_eq_nnNorm]
      rw [← this]; exact hx.ne
    refine Summable.of_norm ?_
    exact NNReal.summable_coe.2 (ENNReal.tsum_coe_ne_top_iff_summable.1 h1)
  -- g := g_{n_1} + ∑ (g_{n_{k+1}} - g_{n_k})（{S < ∞} 上），{S = ∞} 上では g = 0
  let g : X → ℝ := fun x => if T 0 x < ∞ then f 0 x + ∑' k, (f (k + 1) x - f k x) else 0
  -- {S < ∞} 上で f n → g
  have hlim : ∀ x, T 0 x < ∞ → Tendsto (fun n => f n x) atTop (𝓝 (g x)) := by
    intro x hx
    have h1 := (hsum x hx).hasSum.tendsto_sum_nat
    have h2 : ∀ n, f n x = f 0 x + ∑ k ∈ Finset.range n, (f (k + 1) x - f k x) := by
      intro n; rw [Finset.sum_range_sub (fun k => f k x)]; ring
    rw [show g x = f 0 x + ∑' k, (f (k + 1) x - f k x) from if_pos hx]
    exact (h1.const_add (f 0 x)).congr fun n => (h2 n).symm
  have hgm : Measurable g := by
    refine measurable_of_tendsto_metrizable (f := fun n x => if T 0 x < ∞ then f n x else 0)
      (fun n => Measurable.ite (measurableSet_lt (_hTm 0) measurable_const) (hfm n) measurable_const)
      (tendsto_pi_nhds.2 fun x => ?_)
    by_cases hx : T 0 x < ∞
    · simp only [if_pos hx]; exact hlim x hx
    · simp only [if_neg hx]
      rw [show g x = 0 from if_neg hx]
      exact tendsto_const_nhds
  -- 末尾の評価：|g - f_N| ≤ T_N（π-a.e.）
  have hpt : ∀ N, ∀ᵐ x ∂π, ‖g x - f N x‖ₑ ≤ T N x := by
    intro N
    filter_upwards [hSfin] with x hx
    have h1 : Tendsto (fun n => ‖f (N + n) x - f N x‖ₑ) atTop (𝓝 ‖g x - f N x‖ₑ) := by
      have := (hlim x hx).comp (tendsto_add_atTop_iff_nat N |>.2 tendsto_id)
      refine (continuous_enorm.tendsto _).comp ((this.sub_const (f N x)).congr fun n => ?_)
      simp [add_comm]
    refine le_of_tendsto' h1 fun n => ?_
    have h2 : f (N + n) x - f N x = ∑ j ∈ Finset.range n, (f (N + j + 1) x - f (N + j) x) := by
      have := Finset.sum_range_sub (fun j => f (N + j) x) n
      simp only [← add_assoc, add_zero] at this
      exact this.symm
    rw [h2]
    exact (eNorm_sum_le _ _).trans (ENNReal.sum_le_tsum _)
  have hgN : ∀ N, eLpNorm (g - f N) 2 π ≤ (2⁻¹ : ℝ≥0∞) ^ N := fun N =>
    (eLpNorm_mono_eNorm_ae (hgm.aestronglyMeasurable.sub (hfm N).aestronglyMeasurable)
      ((hpt N).mono fun x hx => by rwa [eNorm_eq_self])).trans (hTb N)
  -- g ∈ L²(π)
  have hgL : MemLp g 2 π := by
    have h1 : MemLp (g - f 0) 2 π := (hgN 0).trans_lt (by simp)
    have h2 : MemLp (f 0) 2 π := (Lp.memLp (G 0)).ae_eq (hfe 0)
    simpa using h1.add h2
  -- ‖g - g_{n_k}‖ ≤ 2^{-k} → 0
  refine ⟨hgL.toLp g, ?_⟩
  rw [tendsto_iff_dist_tendsto_zero]
  refine squeeze_zero (fun N => dist_nonneg) (fun N => ?_)
    (tendsto_pow_atTop_nhds_zero_of_lt_one (r := (1 / 2 : ℝ)) (by norm_num) (by norm_num))
  rw [dist_eq_norm, Lp.norm_def]
  have _h1 : eLpNorm (⇑(G N - hgL.toLp g)) 2 π = eLpNorm (g - f N) 2 π := by
    rw [eLpNorm_sub_comm]
    exact eLpNorm_congr_ae ((Lp.coeFn_sub _ _).trans ((hfe N).sub hgL.coeFn_toLp))
  rw [_h1]
  have _h2 : ((2⁻¹ : ℝ≥0∞) ^ N).toReal = (1 / 2 : ℝ) ^ N := by
    rw [← _hhalf, ← ENNReal.ofReal_pow (by norm_num), ENNReal.toReal_ofReal (by positivity)]
  rw [← _h2]
  exact ENNReal.toReal_mono (by simp) (hgN N)

/-- **[tex: rem:rn-l2-notation]** `L²(π)` の内積は `(g,h) = ∫ g h dπ`，ノルムは `‖g‖² = ∫ |g|² dπ`。 -/
theorem l2_spec {X : Type*} [MeasurableSpace X] (π : Measure X) [IsFiniteMeasure π] :
    (∀ g h : Lp ℝ 2 π, ⟪g, h⟫_ℝ = ∫ x, g x * h x ∂π) ∧
    ∀ g : Lp ℝ 2 π, ‖g‖ ^ 2 = ∫ x, |g x| ^ 2 ∂π := by
  refine ⟨fun g h => ?_, fun g => ?_⟩
  · rw [MeasureTheory.L2.inner_def]
    exact integral_congr_ae (Eventually.of_forall fun x => by simp [mul_comm])
  · rw [← real_inner_self_eq_norm_sq, MeasureTheory.L2.inner_def]
    exact integral_congr_ae (Eventually.of_forall fun x => by simp [sq_abs, sq])

/-- **[tex: lem:rn-l2-complete]** `L²` の完備性（Riesz–Fischer）：有限測度 `π` について `L²(π)` は完備。 -/
theorem l2_complete {X : Type*} [MeasurableSpace X] (π : Measure X) [IsFiniteMeasure π] :
    CompleteSpace (Lp ℝ 2 π) := by
  -- 完備性を示せばよい．(g_n) を L²(π) の Cauchy 列とする
  refine UniformSpace.complete_of_cauchySeq_tendsto fun u hu => ?_
  -- 部分列 (g_{n_k}) を ‖g_{n_{k+1}} - g_{n_k}‖ ≤ 2^{-(k+1)} となるように取る
  have _hev : ∀ k : ℕ, ∀ᶠ n in atTop, ∀ m ≥ n, dist (u m) (u n) ≤ (1 / 2 : ℝ) ^ (k + 1) := by
    intro k
    obtain ⟨N, hN⟩ := Metric.cauchySeq_iff.1 hu ((1 / 2 : ℝ) ^ (k + 1)) (by positivity)
    exact eventually_atTop.2 ⟨N, fun n hn m hm => (hN m (hn.trans hm) n hn).le⟩
  obtain ⟨φ, hφm, hφ⟩ := extraction_forall_of_eventually _hev
  have hsub : ∀ k, ‖u (φ (k + 1)) - u (φ k)‖ ≤ (1 / 2 : ℝ) ^ (k + 1) := fun k => by
    rw [← dist_eq_norm]; exact hφ k _ (hφm (Nat.lt_succ_self k)).le
  -- 部分列は g に収束する
  obtain ⟨g, hg⟩ := l2_fast_tendsto π (fun k => u (φ k)) hsub
  -- (g_n) は Cauchy 列なので，全列も g に収束する
  exact ⟨g, tendsto_nhds_of_cauchySeq_of_subseq hu hφm.tendsto_atTop hg⟩

/-- **[tex: thm:rn-hilbert-riesz]** Riesz–Fréchet の表現定理（実 Hilbert 空間）。 -/
theorem hilbert_riesz {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
    [CompleteSpace H] (L : H →ₗ[ℝ] ℝ) (hL : IsBoundedFunctional L) :
    ∃! h : H, ∀ g : H, L g = ⟪h, g⟫_ℝ := by
  obtain ⟨K, -, hK⟩ := hL
  -- 存在
  have hex : ∃ h : H, ∀ g, L g = ⟪h, g⟫_ℝ := by
    -- L = 0 のときは h = 0 とすればよい
    by_cases hL0 : ∀ u, L u = 0
    · exact ⟨0, fun g => by simp [hL0 g]⟩
    push Not at hL0
    obtain ⟨u₀, hu₀⟩ := hL0
    -- L の連続性
    have hLc : Continuous L :=
      AddMonoidHomClass.continuous_of_bound L K (fun u => by simpa [Real.norm_eq_abs] using hK u)
    -- C := {u | L u = 1} は空でなく閉集合
    let C : Set H := {u | L u = 1}
    have _hCne : ((‖·‖) '' C).Nonempty := ⟨_, (L u₀)⁻¹ • u₀, by simp [C, hu₀], rfl⟩
    have hCclosed : IsClosed C := isClosed_eq hLc continuous_const
    have _hCbdd : BddBelow ((‖·‖) '' C) := ⟨0, by rintro _ ⟨u, -, rfl⟩; exact norm_nonneg u⟩
    -- d := inf_{u ∈ C} ‖u‖
    let d : ℝ := sInf ((‖·‖) '' C)
    have hd_le : ∀ u ∈ C, d ≤ ‖u‖ := fun u hu => csInf_le _hCbdd ⟨u, hu, rfl⟩
    have _hd0 : 0 ≤ d := le_csInf _hCne (by rintro _ ⟨u, -, rfl⟩; exact norm_nonneg u)
    -- ‖u n‖ < d + 1/(n+1) となる u n ∈ C を取る
    have _hex : ∀ n : ℕ, ∃ u ∈ C, ‖u‖ < d + 1 / ((n : ℝ) + 1) := by
      intro n
      obtain ⟨_, ⟨u, hu, rfl⟩, hlt⟩ := Real.lt_sInf_add_pos _hCne (by positivity : (0:ℝ) < 1 / ((n:ℝ) + 1))
      exact ⟨u, hu, hlt⟩
    obtain ⟨u, huC, hun⟩ : ∃ u : ℕ → H, (∀ n, u n ∈ C) ∧ ∀ n, ‖u n‖ < d + 1 / ((n : ℝ) + 1) :=
      ⟨fun n => (_hex n).choose, fun n => (_hex n).choose_spec.1, fun n => (_hex n).choose_spec.2⟩
    let e : ℕ → ℝ := fun n => 1 / ((n : ℝ) + 1)
    have _he0 : ∀ n, 0 < e n := fun n => by positivity
    have _he1 : ∀ n, e n ≤ 1 := fun n => by
      simp only [e]; rw [div_le_one (by positivity)]; linarith [(Nat.cast_nonneg n : (0:ℝ) ≤ n)]
    have _he_anti : ∀ N n, N ≤ n → e n ≤ e N := fun N n hNn => by
      simp only [e]
      gcongr
    have _he_lim : Tendsto e atTop (𝓝 0) := tendsto_one_div_add_atTop_nhds_zero_nat
    -- (u n + u m)/2 ∈ C と中線定理から ‖u n - u m‖² ≤ 2‖u n‖² + 2‖u m‖² - 4d²
    have hpar : ∀ n m, ‖u n - u m‖ ^ 2 ≤ 2 * ‖u n‖ ^ 2 + 2 * ‖u m‖ ^ 2 - 4 * d ^ 2 := by
      intro n m
      have hmid : (2:ℝ)⁻¹ • (u n + u m) ∈ C := by
        have h1 : L (u n) = 1 := huC n
        have h2 : L (u m) = 1 := huC m
        show L ((2:ℝ)⁻¹ • (u n + u m)) = 1
        rw [map_smul, map_add, h1, h2, smul_eq_mul]
        norm_num
      have h1 : d ≤ ‖(2:ℝ)⁻¹ • (u n + u m)‖ := hd_le _ hmid
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num)] at h1
      have h2 : 2 * d ≤ ‖u n + u m‖ := by linarith
      have hpl := parallelogram_law_with_norm ℝ (u n) (u m)
      nlinarith [mul_le_mul h2 h2 (by positivity) (norm_nonneg _)]
    -- ‖u n‖² ≤ d² + (2d+1) e n
    have _hsq : ∀ n, ‖u n‖ ^ 2 ≤ d ^ 2 + (2 * d + 1) * e n := by
      intro n
      have h1 := hun n
      have h0 := norm_nonneg (u n)
      have := _he1 n
      have := _he0 n
      nlinarith
    -- よって (u n) は Cauchy 列
    have hcauchy : CauchySeq u := by
      refine cauchySeq_of_le_tendsto_0 (fun N => Real.sqrt (4 * (2 * d + 1) * e N)) ?_ ?_
      · intro n m N hn hm
        rw [dist_eq_norm]
        apply Real.le_sqrt_of_sq_le
        have := hpar n m
        have := _hsq n
        have := _hsq m
        have := _he_anti N n hn
        have := _he_anti N m hm
        nlinarith
      · have : Tendsto (fun N => 4 * (2 * d + 1) * e N) atTop (𝓝 (4 * (2 * d + 1) * 0)) :=
          _he_lim.const_mul _
        rw [mul_zero] at this
        simpa using this.sqrt
    -- 完備性と C の閉性より，ある z ∈ C に収束する
    obtain ⟨z, hz⟩ := cauchySeq_tendsto_of_complete hcauchy
    have hzC : z ∈ C := hCclosed.mem_of_tendsto hz (Eventually.of_forall huC)
    -- ノルムの連続性から ‖z‖ = d
    have _hnorm_d : Tendsto (fun n => ‖u n‖) atTop (𝓝 d) := by
      refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds ?_
        (fun n => hd_le _ (huC n)) (fun n => (hun n).le)
      have := (tendsto_const_nhds (x := d)).add _he_lim
      rw [add_zero] at this
      exact this
    have hzd : ‖z‖ = d := tendsto_nhds_unique hz.norm _hnorm_d
    -- L v = 0 なら (z, v) = 0
    have horth : ∀ v, L v = 0 → ⟪z, v⟫_ℝ = 0 := by
      intro v hv
      have key : ∀ t : ℝ, 0 ≤ 2 * t * ⟪z, v⟫_ℝ + t ^ 2 * ‖v‖ ^ 2 := by
        intro t
        have hmem : z + t • v ∈ C := by
          simp only [C, mem_ofPred_eq, map_add, map_smul, hv, smul_zero, add_zero]
          exact hzC
        have h1 : ‖z‖ ≤ ‖z + t • v‖ := hzd ▸ hd_le _ hmem
        have h2 : ‖z + t • v‖ ^ 2 = ‖z‖ ^ 2 + 2 * t * ⟪z, v⟫_ℝ + t ^ 2 * ‖v‖ ^ 2 := by
          rw [norm_add_sq_real, real_inner_smul_right, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
          ring
        nlinarith [norm_nonneg z]
      set a := ⟪z, v⟫_ℝ
      set b := ‖v‖ ^ 2
      have hb : 0 ≤ b := by positivity
      have := key (-a / (b + 1))
      have hb1 : 0 < b + 1 := by linarith
      have h3 : 0 ≤ (2 * (-a / (b + 1)) * a + (-a / (b + 1)) ^ 2 * b) * (b + 1) ^ 2 :=
        mul_nonneg this (by positivity)
      have h4 : (2 * (-a / (b + 1)) * a + (-a / (b + 1)) ^ 2 * b) * (b + 1) ^ 2
          = - a ^ 2 * (b + 2) := by
        field_simp
        ring
      rw [h4] at h3
      have : a ^ 2 ≤ 0 := by nlinarith
      exact pow_eq_zero_iff (n := 2) (by norm_num) |>.1 (le_antisymm this (sq_nonneg a))
    -- 任意の u について v := u - L(u) z は L v = 0 をみたすから (z, u) = L(u) ‖z‖²
    have hzu : ∀ g, ⟪z, g⟫_ℝ = L g * ‖z‖ ^ 2 := by
      intro g
      have hv : L (g - L g • z) = 0 := by
        simp only [map_sub, map_smul, smul_eq_mul]
        rw [show L z = 1 from hzC]; ring
      have := horth _ hv
      rw [inner_sub_right, real_inner_smul_right, real_inner_self_eq_norm_sq] at this
      linarith
    -- L(z) = 1 より z ≠ 0，h := z / ‖z‖² とする
    have hz0 : z ≠ 0 := by
      rintro rfl
      have : L 0 = 1 := hzC
      simp at this
    have _hzn : ‖z‖ ^ 2 ≠ 0 := by positivity
    refine ⟨(‖z‖ ^ 2)⁻¹ • z, fun g => ?_⟩
    rw [real_inner_smul_left, hzu g]
    field_simp
  -- 一意性：二つの表示元 h, h' があれば u = h - h' を代入して ‖h - h'‖² = 0
  have huniq : ∀ h h' : H, (∀ g, L g = ⟪h, g⟫_ℝ) → (∀ g, L g = ⟪h', g⟫_ℝ) → h = h' := by
    intro h h' hh hh'
    have : ⟪h - h', h - h'⟫_ℝ = 0 := by
      rw [inner_sub_left, ← hh, ← hh', sub_self]
    exact sub_eq_zero.1 (inner_self_eq_zero.1 this)
  obtain ⟨h, hh⟩ := hex
  exact ⟨h, hh, fun h' hh' => huniq h' h hh' hh⟩

end Wasserstein
