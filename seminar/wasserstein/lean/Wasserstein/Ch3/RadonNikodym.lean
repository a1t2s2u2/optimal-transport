import Wasserstein.Ch2.Existence

/-!
# 第3章 §Radon–Nikodym の定理（tex: `main/02_disintegration.tex`）

記号は北別府 p.57 に合わせ，可測空間を `(X, Σ)` とする。
-/

open MeasureTheory Set Filter Topology
open scoped ENNReal NNReal

namespace Wasserstein

variable {X : Type*} [MeasurableSpace X]

/-- **[tex: lem:rn-integral-formula]** 密度による積分公式。 -/
theorem integral_formula (μ π : Measure X) (w : X → ℝ≥0∞) (hw : Measurable w)
    (h : ∀ A, MeasurableSet A → μ A = ∫⁻ x in A, w x ∂π) :
    ∀ u : X → ℝ≥0∞, Measurable u → ∫⁻ x, u x ∂μ = ∫⁻ x, u x * w x ∂π := by
  intro u hu
  refine Measurable.ennreal_induction
    (motive := fun u => ∫⁻ x, u x ∂μ = ∫⁻ x, u x * w x ∂π) ?_ ?_ ?_ hu
  · -- tex: u = c 1_s のとき：仮定そのもの（の定数倍）
    intro c s hs
    have indicator_case : ∫⁻ x, s.indicator (fun _ => c) x ∂μ = c * μ s ∧
        c * μ s = c * ∫⁻ x in s, w x ∂π ∧
        c * ∫⁻ x in s, w x ∂π = ∫⁻ x, s.indicator (fun _ => c) x * w x ∂π := by
      refine ⟨lintegral_indicator_const hs c, by rw [h s hs], ?_⟩
      have e : (fun x => s.indicator (fun _ => c) x * w x) = s.indicator (fun x => c * w x) := by
        funext x; by_cases hx : x ∈ s <;> simp [hx]
      rw [e, lintegral_indicator hs, lintegral_const_mul c hw]
    exact indicator_case.1.trans (indicator_case.2.1.trans indicator_case.2.2)
  · -- tex: 積分の線形性から非負単関数について成り立つ
    intro f g _ hf hg ihf ihg
    have sum_case : ∫⁻ x, f x + g x ∂μ = ∫⁻ x, f x ∂μ + ∫⁻ x, g x ∂μ ∧
        ∫⁻ x, f x ∂μ + ∫⁻ x, g x ∂μ = ∫⁻ x, f x * w x ∂π + ∫⁻ x, g x * w x ∂π ∧
        ∫⁻ x, f x * w x ∂π + ∫⁻ x, g x * w x ∂π = ∫⁻ x, (f x + g x) * w x ∂π :=
      ⟨lintegral_add_left hf _, by rw [ihf, ihg], by
        simp only [add_mul]; exact (lintegral_add_left (f := fun x => f x * w x) (hf.mul hw) _).symm⟩
    simp only [Pi.add_apply]
    rw [sum_case.1, sum_case.2.1, sum_case.2.2]
  · -- tex: s_n ↑ u に対し s_n w ↑ u w なので，両辺に単調収束定理を用いる
    intro s hs hmono ih
    have limit_left : Tendsto (fun n => ∫⁻ x, s n x ∂μ) atTop (𝓝 (∫⁻ x, ⨆ n, s n x ∂μ)) :=
      mct μ s (fun x => ⨆ n, s n x) hs (fun x m n hmn => hmono hmn x)
        (fun x => tendsto_atTop_iSup (fun m n hmn => hmono hmn x))
    have limit_right : Tendsto (fun n => ∫⁻ x, s n x * w x ∂π) atTop
        (𝓝 (∫⁻ x, (⨆ n, s n x) * w x ∂π)) :=
      mct π (fun n x => s n x * w x) (fun x => (⨆ n, s n x) * w x) (fun n => (hs n).mul hw)
        (fun x m n hmn => mul_le_mul_left (hmono hmn x) _)
        (fun x => by
          rw [ENNReal.iSup_mul]
          exact tendsto_atTop_iSup (fun m n hmn => mul_le_mul_left (hmono hmn x) _))
    simp only [ih] at limit_left
    simpa using tendsto_nhds_unique limit_left limit_right

/-- **[tex: lem:rn-pointwise-bound]** 積分の比較による各点評価。 -/
theorem pointwise_bound (μ : Measure X) [IsFiniteMeasure μ] (u : X → ℝ) (hu : Measurable u)
    (hui : Integrable u μ) (c : ℝ)
    (h : ∀ A, MeasurableSet A → ∫ x in A, u x ∂μ ≤ c * (μ A).toReal) :
    ∀ᵐ x ∂μ, u x ≤ c := by
  -- E_n := {u ≥ c + 1/(n+1)}
  let E : ℕ → Set X := fun n => {x | c + 1 / ((n : ℝ) + 1) ≤ u x}
  -- u は可測なので E_n ∈ Σ
  have hEm : ∀ n, MeasurableSet (E n) := fun n => measurableSet_le measurable_const hu
  have hE0 : ∀ n, μ (E n) = 0 := by
    intro n
    have hpos : (0 : ℝ) < 1 / ((n : ℝ) + 1) := by positivity
    -- c μ(E_n) ≥ ∫_{E_n} u dμ ≥ (c + 1/(n+1)) μ(E_n)
    have h1 := h (E n) (hEm n)
    have h2 : μ.real (E n) • (c + 1 / ((n : ℝ) + 1)) ≤ ∫ x in E n, u x ∂μ :=
      setIntegral_ge_of_const_le (hEm n) (measure_ne_top μ _) (fun x hx => hx) hui.integrableOn
    rw [smul_eq_mul] at h2
    have h1' : ∫ x in E n, u x ∂μ ≤ c * μ.real (E n) := h1
    -- μ(E_n) < ∞ から μ(E_n)/(n+1) ≤ 0，すなわち μ(E_n) = 0
    have h3 : 1 / ((n : ℝ) + 1) * μ.real (E n) ≤ 1 / ((n : ℝ) + 1) * 0 := by nlinarith
    have h4 : μ.real (E n) = 0 :=
      le_antisymm (le_of_mul_le_mul_left h3 hpos) measureReal_nonneg
    exact (measureReal_eq_zero_iff (measure_ne_top μ _)).1 h4
  -- tex: {u > c} は ⋃_n E_n に含まれる
  have cover : {x | c < u x} ⊆ ⋃ n, E n := by
    intro x hx
    obtain ⟨n, hn⟩ := exists_nat_one_div_lt (sub_pos.2 (show c < u x from hx))
    exact mem_iUnion.2 ⟨n, show c + 1 / ((n : ℝ) + 1) ≤ u x by linarith⟩
  rw [ae_iff]
  refine measure_mono_null ?_ (measure_iUnion_null hE0)
  intro x hx
  exact cover (not_le.1 hx)

/-- **[tex: lem:rn-ae-unique]** 積分の一致による a.e. 一意性。
Radon–Nikodym の定理の証明の Step 3 と測度分解で用いる。 -/
theorem ae_eq_of_setIntegral_eq (μ : Measure X) [IsFiniteMeasure μ] (u v : X → ℝ)
    (hu : Measurable u) (hv : Measurable v) (hui : Integrable u μ) (hvi : Integrable v μ)
    (h : ∀ A, MeasurableSet A → ∫ x in A, u x ∂μ = ∫ x in A, v x ∂μ) :
    u =ᵐ[μ] v := by
  -- ∫_A (u - v) dμ = 0 ≤ 0 · μ(A) に補題 pointwise_bound を用いる（c = 0）
  have huv : ∀ᵐ x ∂μ, u x - v x ≤ 0 := by
    refine pointwise_bound μ (fun x => u x - v x) (hu.sub hv) (hui.sub hvi) 0 fun A hA => ?_
    rw [integral_sub hui.integrableOn hvi.integrableOn, h A hA]; simp
  -- u, v を入れ替える
  have hvu : ∀ᵐ x ∂μ, v x - u x ≤ 0 := by
    refine pointwise_bound μ (fun x => v x - u x) (hv.sub hu) (hvi.sub hui) 0 fun A hA => ?_
    rw [integral_sub hvi.integrableOn hui.integrableOn, h A hA]; simp
  filter_upwards [huv, hvu] with x h1 h2
  linarith

-- 実数値の積分表示 m(A) = ∫_A φ dρ（φ ≥ 0）を `∫⁻` による表示に書き換える
private lemma measure_eq_lintegral_of_real (m ρ : Measure X) [IsFiniteMeasure m]
    (φ : X → ℝ) (hφ0 : ∀ x, 0 ≤ φ x) (hφi : Integrable φ ρ) {A : Set X}
    (hA : m.real A = ∫ x in A, φ x ∂ρ) : m A = ∫⁻ x in A, ENNReal.ofReal (φ x) ∂ρ := by
  rw [← ofReal_integral_eq_lintegral_ofReal hφi.integrableOn (ae_of_all _ hφ0), ← hA,
    ofReal_measureReal (measure_ne_top m A)]

/-- **[tex: thm:meas-radon-nikodym]** Radon–Nikodym の定理（有限測度の場合；北別府 Cor 4.6.2）。 -/
theorem radon_nikodym (μ ν : Measure X) [IsFiniteMeasure μ] [IsFiniteMeasure ν]
    (hνμ : AbsCont ν μ) :
    ∃ f : X → ℝ, Measurable f ∧ (∀ x, 0 ≤ f x) ∧ Integrable f μ ∧
      (∀ A, MeasurableSet A → ν A = ∫⁻ x in A, ENNReal.ofReal (f x) ∂μ) ∧
      ∀ g : X → ℝ, Measurable g → (∀ x, 0 ≤ g x) → Integrable g μ →
        (∀ A, MeasurableSet A → ν A = ∫⁻ x in A, ENNReal.ofReal (g x) ∂μ) → f =ᵐ[μ] g := by
  classical
  /- 1. π = μ + ν に関する表示を作る． -/
  let π : Measure X := μ + ν
  have hνπ : ν ≤ π := Measure.le_add_left le_rfl
  have _hνπac : ν ≪ π := Measure.absolutelyContinuous_of_le hνπ
  -- L²(π) の元は（π が有限なので）π-可積分，ν ≤ π より ν-可積分
  have _hintπ : ∀ g : Lp ℝ 2 π, Integrable (g : X → ℝ) π := fun g =>
    (Lp.memLp g).integrable (by norm_num)
  have _hint : ∀ g : Lp ℝ 2 π, Integrable (g : X → ℝ) ν := fun g => (_hintπ g).mono_measure hνπ
  -- L(g) := ∫ g dν．ν ≤ π なので代表元によらない
  obtain ⟨L, hLdef⟩ : ∃ L : Lp ℝ 2 π →ₗ[ℝ] ℝ, ∀ g, L g = ∫ x, g x ∂ν :=
    ⟨{ toFun := fun g => ∫ x, g x ∂ν,
       map_add' := fun g₁ g₂ => by
         rw [← integral_add (_hint g₁) (_hint g₂)]
         exact integral_congr_ae (_hνπac.ae_le (Lp.coeFn_add g₁ g₂)),
       map_smul' := fun c g => by
         simp only [RingHom.id_apply, smul_eq_mul]
         rw [← integral_const_mul]
         exact integral_congr_ae (_hνπac.ae_le (Lp.coeFn_smul c g)) }, fun _ => rfl⟩
  -- Cauchy–Schwarz（定理 meas-holder の r = r' = 2）より
  -- |L(g)| ≤ ∫|g| dν ≤ ν(X)^{1/2} (∫|g|² dν)^{1/2} ≤ ν(X)^{1/2} ‖g‖_{L²(π)}
  have hLb : IsBoundedFunctional L := by
    refine ⟨((ν univ) ^ (1 / 2 : ℝ)).toReal, ENNReal.toReal_nonneg, fun g => ?_⟩
    -- g の可測な代表元 g'（π-a.e.，したがって ν-a.e. に g と一致）
    set g' : X → ℝ := (Lp.aestronglyMeasurable g).mk _ with hg'
    have hg'm : Measurable g' := (Lp.aestronglyMeasurable g).stronglyMeasurable_mk.measurable
    have hgg'π : (g : X → ℝ) =ᵐ[π] g' := (Lp.aestronglyMeasurable g).ae_eq_mk
    have hgg' : (g : X → ℝ) =ᵐ[ν] g' := _hνπac.ae_le hgg'π
    -- ∫|g'|² dπ は ‖g‖² に等しく有限
    have hsq : ∀ m : Measure X, ∫⁻ x, ENNReal.ofReal (|g' x| ^ (2 : ℝ)) ∂m =
        ∫⁻ x, ‖g' x‖ₑ ^ (2 : ℝ) ∂m := fun m => by
      congr 1; ext x
      rw [Real.enorm_eq_ofReal_abs, ENNReal.ofReal_rpow_of_nonneg (abs_nonneg _) (by norm_num)]
    have hnorm : eLpNorm (g : X → ℝ) 2 π =
        (∫⁻ x, ENNReal.ofReal (|g' x| ^ (2 : ℝ)) ∂π) ^ (1 / 2 : ℝ) := by
      rw [eLpNorm_congr_ae hgg'π, eLpNorm_eq_lintegral_rpow_eNorm_toReal (by norm_num) (by norm_num)
        hg'm.aestronglyMeasurable, hsq]
      norm_num
    have hπfin : ∫⁻ x, ENNReal.ofReal (|g' x| ^ (2 : ℝ)) ∂π < ∞ := by
      have h := Lp.eLpNorm_lt_top g
      rw [hnorm] at h
      have h' := ENNReal.rpow_lt_top_of_nonneg (by norm_num : (0 : ℝ) ≤ 2) h.ne
      rwa [← ENNReal.rpow_mul, show (1 / 2 : ℝ) * 2 = 1 by norm_num, ENNReal.rpow_one] at h'
    -- ν ≤ π より ∫|g'|² dν ≤ ∫|g'|² dπ
    have hνπsq : ∫⁻ x, ENNReal.ofReal (|g' x| ^ (2 : ℝ)) ∂ν ≤
        ∫⁻ x, ENNReal.ofReal (|g' x| ^ (2 : ℝ)) ∂π := lintegral_mono' hνπ le_rfl
    have hone : ∫⁻ _x, ENNReal.ofReal (|(1 : ℝ)| ^ (2 : ℝ)) ∂ν = ν univ := by simp
    -- Hölder の不等式（r = r' = 2，g' と 1 に適用）
    have hH := holder ν hg'm measurable_const (r := 2) (r' := 2) (by norm_num) (by norm_num)
      (by norm_num) (hνπsq.trans_lt hπfin) (by rw [hone]; exact measure_lt_top ν univ)
    simp only [mul_one] at hH
    rw [hone] at hH
    -- |L(g)| ≤ ∫|g| dν = ∫|g'| dν
    have h1 : |L g| ≤ ∫ x, |g x| ∂ν := hLdef g ▸ abs_integral_le_integral_abs
    have h2 : ∫ x, |g x| ∂ν = (∫⁻ x, ENNReal.ofReal |g' x| ∂ν).toReal := by
      rw [integral_congr_ae (hgg'.mono fun x hx => by rw [hx]),
        integral_eq_lintegral_of_nonneg_ae (Eventually.of_forall fun x => abs_nonneg _)
          (hg'm.abs.aestronglyMeasurable)]
    have hfin : ν univ ^ (1 / 2 : ℝ) ≠ ∞ :=
      ENNReal.rpow_ne_top_of_nonneg (by norm_num) (measure_ne_top ν univ)
    have hπfin' : (∫⁻ x, ENNReal.ofReal (|g' x| ^ (2 : ℝ)) ∂π) ^ (1 / 2 : ℝ) ≠ ∞ :=
      ENNReal.rpow_ne_top_of_nonneg (by norm_num) hπfin.ne
    calc |L g| ≤ (∫⁻ x, ENNReal.ofReal |g' x| ∂ν).toReal := h2 ▸ h1
      _ ≤ ((∫⁻ x, ENNReal.ofReal (|g' x| ^ (2 : ℝ)) ∂π) ^ (1 / 2 : ℝ) *
            ν univ ^ (1 / 2 : ℝ)).toReal := by
          refine ENNReal.toReal_mono (ENNReal.mul_ne_top hπfin' hfin) (hH.trans ?_)
          gcongr
      _ = ((ν univ) ^ (1 / 2 : ℝ)).toReal * ‖g‖ := by
          rw [ENNReal.toReal_mul, Lp.norm_def, hnorm, mul_comm]
  -- Riesz–Fréchet の表現定理（L²(π) の完備性は補題 l2_complete による）
  obtain ⟨h, hh, -⟩ := @hilbert_riesz (Lp ℝ 2 π) _ _ (l2_complete π) L hLb
  -- 𝟙_A ∈ L²(π) を代入して ν(A) = ∫_A h dπ
  have hνA : ∀ A, MeasurableSet A → ν.real A = ∫ x in A, h x ∂π := by
    intro A hA
    have h1 := hh (indicatorConstLp 2 hA (measure_ne_top π A) (1 : ℝ))
    rw [real_inner_comm, L2.inner_indicatorConstLp_one, hLdef] at h1
    rw [← h1, integral_congr_ae (_hνπac.ae_le indicatorConstLp_coeFn),
      integral_indicator_const _ hA, smul_eq_mul, mul_one]
  -- h の可測な代表元 k を取る
  obtain ⟨k, hkm, hke⟩ : ∃ k : X → ℝ, Measurable k ∧ (h : X → ℝ) =ᵐ[π] k :=
    ⟨_, (Lp.aestronglyMeasurable h).stronglyMeasurable_mk.measurable, (Lp.aestronglyMeasurable h).ae_eq_mk⟩
  -- π が有限なので h（したがって k）は π-可積分
  have hki : Integrable k π := (_hintπ h).congr hke
  have hνk : ∀ A, MeasurableSet A → ν.real A = ∫ x in A, k x ∂π := fun A hA => by
    rw [hνA A hA]; exact integral_congr_ae (ae_restrict_of_ae hke)
  -- μ(A) = π(A) - ν(A) = ∫_A (1 - k) dπ
  have hμk : ∀ A, MeasurableSet A → μ.real A = ∫ x in A, (1 - k x) ∂π := fun A hA => by
    rw [integral_sub (integrable_const _).integrableOn hki.integrableOn, setIntegral_const,
      ← hνk A hA, measureReal_add_apply]
    simp
  -- 補題 pointwise_bound を -k と k - 1（c = 0）に適用して 0 ≤ k ≤ 1（π-a.e.）
  have hk0 : ∀ᵐ x ∂π, -k x ≤ 0 := by
    refine pointwise_bound π (fun x => -k x) hkm.neg hki.neg 0 fun A hA => ?_
    rw [integral_neg, ← hνk A hA, zero_mul]
    exact neg_nonpos.2 measureReal_nonneg
  have hk1 : ∀ᵐ x ∂π, k x - 1 ≤ 0 := by
    refine pointwise_bound π (fun x => k x - 1) (hkm.sub measurable_const)
      (hki.sub (integrable_const _)) 0 fun A hA => ?_
    have : ∫ x in A, (k x - 1) ∂π = -∫ x in A, (1 - k x) ∂π := by
      rw [← integral_neg]; congr 1; ext x; ring
    rw [this, ← hμk A hA, zero_mul]
    exact neg_nonpos.2 measureReal_nonneg
  -- 例外集合上で 0 と定め直し，各点で 0 ≤ h₁ ≤ 1 とする
  let h₁ : X → ℝ := fun x => if 0 ≤ k x ∧ k x ≤ 1 then k x else 0
  have hh₁m : Measurable h₁ :=
    Measurable.ite ((measurableSet_le measurable_const hkm).inter
      (measurableSet_le hkm measurable_const)) hkm measurable_const
  have hh₁e : k =ᵐ[π] h₁ := by
    filter_upwards [hk0, hk1] with x h0 h1
    have : 0 ≤ k x ∧ k x ≤ 1 := ⟨by linarith, by linarith⟩
    simp only [h₁, ite_eq_left this]
  have hh₁0 : ∀ x, 0 ≤ h₁ x := fun x => by
    simp only [h₁]; split_ifs with hx
    · exact hx.1
    · exact le_rfl
  have hh₁1 : ∀ x, h₁ x ≤ 1 := fun x => by
    simp only [h₁]; split_ifs with hx
    · exact hx.2
    · norm_num
  have _hh₁i : Integrable h₁ π := hki.congr hh₁e
  have hνE : ∀ A, MeasurableSet A → ν A = ∫⁻ x in A, ENNReal.ofReal (h₁ x) ∂π := by
    intro A hA
    refine measure_eq_lintegral_of_real ν π h₁ hh₁0 _hh₁i ?_
    rw [hνk A hA]; exact integral_congr_ae (ae_restrict_of_ae hh₁e)
  have hμE : ∀ A, MeasurableSet A → μ A = ∫⁻ x in A, ENNReal.ofReal (1 - h₁ x) ∂π := by
    intro A hA
    refine measure_eq_lintegral_of_real μ π (fun x => 1 - h₁ x)
      (fun x => sub_nonneg.2 (hh₁1 x)) ((integrable_const _).sub _hh₁i) ?_
    rw [hμk A hA]
    exact integral_congr_ae (ae_restrict_of_ae (hh₁e.mono fun x hx => by simp [hx]))
  /- 2. μ に関する密度 f を取り出す． -/
  -- B := {h₁ = 1} は μ(B) = 0，ν ≪ μ により ν(B) = 0，したがって π(B) = 0
  let B : Set X := {x | h₁ x = 1}
  have hBm : MeasurableSet B := measurableSet_eq_fun hh₁m measurable_const
  have hμB : μ B = 0 := by
    rw [hμE B hBm, setLIntegral_congr_fun hBm (g := fun _ => 0) (fun x hx => by
      simp only [B, mem_ofPred_eq] at hx; simp [hx])]
    simp
  have hνB : ν B = 0 := hνμ B hBm hμB
  have hπB : π B = 0 := by rw [add_apply, hμB, hνB, add_zero]
  -- f := h₁/(1 - h₁)（h₁ < 1），0（h₁ = 1）
  let f : X → ℝ := fun x => if h₁ x < 1 then h₁ x / (1 - h₁ x) else 0
  have hfm : Measurable f :=
    Measurable.ite (measurableSet_lt hh₁m measurable_const)
      (hh₁m.div (measurable_const.sub hh₁m)) measurable_const
  have hf0 : ∀ x, 0 ≤ f x := fun x => by
    simp only [f]; split_ifs
    · exact div_nonneg (hh₁0 x) (sub_nonneg.2 (hh₁1 x))
    · exact le_rfl
  -- 補題 integral_formula を w = 1 - h₁，u = 𝟙_A f に適用する
  have hfν : ∀ A, MeasurableSet A → ν A = ∫⁻ x in A, ENNReal.ofReal (f x) ∂μ := by
    intro A hA
    have hw : Measurable fun x => ENNReal.ofReal (1 - h₁ x) :=
      ENNReal.measurable_ofReal.comp (measurable_const.sub hh₁m)
    have h1 := integral_formula μ π _ hw hμE (A.indicator fun x => ENNReal.ofReal (f x))
      ((ENNReal.measurable_ofReal.comp hfm).indicator hA)
    rw [lintegral_indicator hA] at h1
    rw [h1]
    have h2 : (fun x => A.indicator (fun x => ENNReal.ofReal (f x)) x * ENNReal.ofReal (1 - h₁ x))
        = A.indicator (fun x => ENNReal.ofReal (f x) * ENNReal.ofReal (1 - h₁ x)) :=
      funext fun x => (Set.indicator_mul_left A (fun x => ENNReal.ofReal (f x))
        (fun x => ENNReal.ofReal (1 - h₁ x))).symm
    rw [h2, lintegral_indicator hA, hνE A hA]
    -- f (1 - h₁) = h₁ は X \ B 上で成り立ち，π(B) = 0
    refine setLIntegral_congr_fun_ae hA ?_
    filter_upwards [measure_eq_zero_iff_ae_notMem.1 hπB] with x hxB _
    have hlt : h₁ x < 1 := lt_of_le_of_ne (hh₁1 x) hxB
    rw [← ENNReal.ofReal_mul (hf0 x)]
    congr 1
    simp only [f, ite_eq_left hlt]
    exact (div_mul_cancel₀ _ (sub_pos.2 hlt).ne').symm
  -- 特に ∫ f dμ = ν(X) < ∞ であり，f は μ-可積分
  have hfi : Integrable f μ := by
    refine ⟨hfm.aestronglyMeasurable, (hasFiniteIntegral_iff_ofReal (ae_of_all _ hf0)).2 ?_⟩
    have := hfν univ MeasurableSet.univ
    rw [Measure.restrict_univ] at this
    rw [← this]
    exact measure_lt_top ν univ
  refine ⟨f, hfm, hf0, hfi, hfν, ?_⟩
  /- 3. 一意性． -/
  intro g hgm hg0 hgi hgν
  -- tex: f と g は集合上の積分がすべて一致する
  have same_integrals : ∀ A, MeasurableSet A → ∫ x in A, f x ∂μ = ∫ x in A, g x ∂μ := by
    intro A hA
    rw [integral_eq_lintegral_of_nonneg_ae (ae_of_all _ hf0) hfm.aestronglyMeasurable,
      integral_eq_lintegral_of_nonneg_ae (ae_of_all _ hg0) hgm.aestronglyMeasurable,
      ← hfν A hA, ← hgν A hA]
  exact ae_eq_of_setIntegral_eq μ f g hfm hgm hfi hgi same_integrals

/-- **[tex: cor:rn-density-integral]** 密度による積分の書き換え。 -/
theorem density_integral (μ ν : Measure X) (f : X → ℝ) (hf : Measurable f) (_hf0 : ∀ x, 0 ≤ f x)
    (hfν : ∀ A, MeasurableSet A → ν A = ∫⁻ x in A, ENNReal.ofReal (f x) ∂μ) :
    ∀ g : X → ℝ≥0∞, Measurable g → ∫⁻ x, g x ∂ν = ∫⁻ x, g x * ENNReal.ofReal (f x) ∂μ := by
  -- tex: 補題 integral_formula を (μ, π, w) := (ν, μ, f) として用いる
  have formula : ∀ g : X → ℝ≥0∞, Measurable g →
      ∫⁻ x, g x ∂ν = ∫⁻ x, g x * ENNReal.ofReal (f x) ∂μ :=
    integral_formula ν μ (fun x => ENNReal.ofReal (f x)) (ENNReal.measurable_ofReal.comp hf) hfν
  exact formula

/-- **[tex: rem:rn-null-characterization]** 絶対連続性の二つの定義（零集合による定義と ε-δ による定義）の同値性。 -/
theorem absCont_iff_eps_delta (μ ν : Measure X)
    [IsFiniteMeasure μ] [IsFiniteMeasure ν] :
    AbsCont ν μ ↔
      ∀ ε : ℝ, 0 < ε → ∃ δ : ℝ, 0 < δ ∧ ∀ A, MeasurableSet A →
        μ A < ENNReal.ofReal δ → ν A < ENNReal.ofReal ε := by
  -- ε-δ の条件から零集合の条件は直ちに従う
  have _backward : (∀ ε : ℝ, 0 < ε → ∃ δ : ℝ, 0 < δ ∧ ∀ A, MeasurableSet A →
      μ A < ENNReal.ofReal δ → ν A < ENNReal.ofReal ε) → AbsCont ν μ := by
    intro H A hA hμA
    by_contra hne
    have hpos : 0 < (ν A).toReal := ENNReal.toReal_pos hne (measure_ne_top ν A)
    obtain ⟨δ, hδ, hδA⟩ := H _ hpos
    have := hδA A hA (by rw [hμA]; exact ENNReal.ofReal_pos.2 hδ)
    rw [ENNReal.ofReal_toReal (measure_ne_top ν A)] at this
    exact lt_irrefl _ this
  have forward : AbsCont ν μ → ∀ ε : ℝ, 0 < ε → ∃ δ : ℝ, 0 < δ ∧ ∀ A, MeasurableSet A →
      μ A < ENNReal.ofReal δ → ν A < ENNReal.ofReal ε := by
    intro hνμ ε hε
    -- Radon–Nikodym の定理で ν(A) = ∫_A f dμ と表す
    obtain ⟨f, hfm, hf0, -, hfν, -⟩ := radon_nikodym μ ν hνμ
    have _hFm : Measurable fun x => ENNReal.ofReal (f x) := ENNReal.measurable_ofReal.comp hfm
    have _htot : ∫⁻ x, ENNReal.ofReal (f x) ∂μ = ν univ := by
      rw [hfν univ MeasurableSet.univ, Measure.restrict_univ]
    have _htot_ne : ∫⁻ x, ENNReal.ofReal (f x) ∂μ ≠ ∞ := _htot ▸ measure_ne_top ν univ
    -- 切断 f 𝟙_{f ≤ n} ↑ f と単調収束定理より ∫ f 𝟙_{f ≤ n} dμ → ∫ f dμ
    let g : ℕ → X → ℝ≥0∞ := fun n y => {x | f x ≤ n}.indicator (fun x => ENNReal.ofReal (f x)) y
    have _hgm : ∀ n, Measurable (g n) := fun n =>
      _hFm.indicator (measurableSet_le hfm measurable_const)
    have _hgmono : ∀ x, Monotone fun n => g n x := by
      intro x n m hnm
      simp only [g]
      by_cases hn : f x ≤ n
      · have hm : f x ≤ m := hn.trans (by exact_mod_cast hnm)
        simp [indicator_of_mem, hn, hm]
      · simp [indicator_of_notMem, hn]
    have _hglim : ∀ x, Tendsto (fun n => g n x) atTop (𝓝 (ENNReal.ofReal (f x))) := by
      intro x
      obtain ⟨N, hN⟩ := exists_nat_ge (f x)
      refine tendsto_atTop_of_eventually_const (i₀ := N) fun n hn => ?_
      have : f x ≤ n := hN.trans (by exact_mod_cast hn)
      simp [g, indicator_of_mem, this]
    have hmct : Tendsto (fun n => ∫⁻ x, g n x ∂μ) atTop (𝓝 (∫⁻ x, ENNReal.ofReal (f x) ∂μ)) :=
      mct μ g _ _hgm _hgmono _hglim
    -- ∫_{f > n} f dμ = ∫ f dμ - ∫ f 𝟙_{f ≤ n} dμ → 0
    let r : ℕ → X → ℝ≥0∞ := fun n y => {x | f x ≤ n}ᶜ.indicator (fun x => ENNReal.ofReal (f x)) y
    have _hgr : ∀ n, ∫⁻ x, r n x ∂μ = ∫⁻ x, ENNReal.ofReal (f x) ∂μ - ∫⁻ x, g n x ∂μ := by
      intro n
      have _hsplit : ∀ x, g n x + r n x = ENNReal.ofReal (f x) := fun x => by
        simp only [g, r]
        exact indicator_self_add_compl_apply _ _ x
      have _hne : ∫⁻ x, g n x ∂μ ≠ ∞ :=
        ne_top_of_le_ne_top _htot_ne (lintegral_mono fun x => (_hsplit x) ▸ le_self_add)
      rw [← lintegral_congr _hsplit, lintegral_add_left (_hgm n), ENNReal.add_sub_cancel_left _hne]
    have hr0 : Tendsto (fun n => ∫⁻ x, r n x ∂μ) atTop (𝓝 0) := by
      simp_rw [_hgr]
      have := ENNReal.Tendsto.sub (tendsto_const_nhds (x := ∫⁻ x, ENNReal.ofReal (f x) ∂μ))
        hmct (Or.inl _htot_ne)
      rwa [tsub_self] at this
    -- これが ε/2 未満となる n ≥ 1 を取る
    have _hε2 : (0 : ℝ≥0∞) < ENNReal.ofReal (ε / 2) := ENNReal.ofReal_pos.2 (by linarith)
    obtain ⟨n, hn, hn1⟩ :=
      ((hr0.eventually (gt_mem_nhds _hε2)).and (eventually_ge_atTop 1)).exists
    have _hnpos : (0 : ℝ) < n := by exact_mod_cast hn1
    -- δ := ε / (2n)
    refine ⟨ε / (2 * n), by positivity, fun A hA hμA => ?_⟩
    -- ν(A) ≤ ∫_{f > n} f dμ + n μ(A) < ε
    have _hpt : ∀ x, ENNReal.ofReal (f x) ≤ r n x + n := by
      intro x
      by_cases hx : f x ≤ n
      · have : ENNReal.ofReal (f x) ≤ n := by
          rw [← ENNReal.ofReal_natCast]; exact ENNReal.ofReal_le_ofReal hx
        exact this.trans le_add_self
      · simp only [r, indicator_of_mem (show x ∈ {x | f x ≤ n}ᶜ from hx)]
        exact le_self_add
    have h1 : ν A ≤ ∫⁻ x, r n x ∂μ + n * μ A := by
      rw [hfν A hA]
      calc ∫⁻ x in A, ENNReal.ofReal (f x) ∂μ ≤ ∫⁻ x in A, (r n x + n) ∂μ := lintegral_mono _hpt
        _ = ∫⁻ x in A, r n x ∂μ + n * μ A := by
          rw [lintegral_add_right _ measurable_const, setLIntegral_const, mul_comm]
        _ ≤ ∫⁻ x, r n x ∂μ + n * μ A := by
          gcongr; exact Measure.restrict_le_self
    have h2 : (n : ℝ≥0∞) * μ A ≤ ENNReal.ofReal (ε / 2) := by
      calc (n : ℝ≥0∞) * μ A ≤ n * ENNReal.ofReal (ε / (2 * n)) := by gcongr
        _ = ENNReal.ofReal (ε / 2) := by
          rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg n)]
          congr 1
          field_simp
    calc ν A ≤ ∫⁻ x, r n x ∂μ + n * μ A := h1
      _ < ENNReal.ofReal (ε / 2) + ENNReal.ofReal (ε / 2) :=
          ENNReal.add_lt_add_of_lt_of_le (ne_top_of_le_ne_top ENNReal.ofReal_ne_top h2) hn h2
      _ = ENNReal.ofReal ε := by
          rw [← ENNReal.ofReal_add (by linarith) (by linarith)]; congr 1; ring
  exact ⟨forward, _backward⟩

end Wasserstein
