import Wasserstein.Foundations.Metric

/-!
# 付録：測度と可測関数・収束定理（tex: §測度と可測関数，§指示関数と a.e.，§収束定理）
-/

open MeasureTheory Set Filter Topology
open scoped ENNReal NNReal

namespace Wasserstein

section

variable {Ω : Type*}

/-- **[tex: thm:meas-pi-lambda]**（既知）Dynkin の π-λ 定理。
π-系 `C` が λ-系 `D` に含まれるならば `σ(C) ⊆ D`。 -/
theorem pi_lambda (𝒞 𝒟 : Set (Set Ω)) (hC : IsPiSystemTex 𝒞) (hD : IsLambdaSystem 𝒟)
    (hCD : 𝒞 ⊆ 𝒟) :
    ∀ A, MeasurableSet[MeasurableSpace.generateFrom 𝒞] A → A ∈ 𝒟 := by
  intro A hA
  -- Mathlib の π-系（交わりが空でないときだけ閉じる）は tex の π-系から従う
  have hpi : IsPiSystem 𝒞 := fun s hs t ht _ => hC.2 s hs t ht
  have hempty : (∅ : Set Ω) ∈ 𝒟 := by
    have := hD.2.1 univ hD.1
    rwa [sdiff_self] at this
  exact MeasurableSpace.induction_on_inter (m := MeasurableSpace.generateFrom 𝒞)
    (C := fun s _ => s ∈ 𝒟) rfl hpi hempty (fun t ht => hCD ht)
    (fun t _ ht => by rw [compl_eq_univ_sdiff]; exact hD.2.1 t ht)
    (fun f hdisj _ hf => hD.2.2 f hf hdisj) A hA

/-- **[tex: thm:meas-uniqueness]** 有限測度の一致定理。 -/
theorem measure_eq_of_piSystem {m : MeasurableSpace Ω} (𝒞 : Set (Set Ω))
    (hm : m = MeasurableSpace.generateFrom 𝒞) (hC : IsPiSystemTex 𝒞)
    (μ ν : Measure Ω) [IsFiniteMeasure μ] [IsFiniteMeasure ν]
    (huniv : μ univ = ν univ) (hCeq : ∀ A ∈ 𝒞, μ A = ν A) : μ = ν := by
  -- tex: D := {A ∈ σ(𝒞) | μ(A) = ν(A)} とおく
  let D : Set (Set Ω) := {A | MeasurableSet[m] A ∧ μ A = ν A}
  have hD : IsLambdaSystem D := by
    -- tex: 全測度の一致から Ω ∈ D
    refine ⟨⟨MeasurableSet.univ, huniv⟩, ?_, ?_⟩
    · -- tex: 有限性より補集合についても一致する
      rintro A ⟨hA, hμν⟩
      refine ⟨MeasurableSet.univ.diff hA, ?_⟩
      rw [measure_sdiff (subset_univ A) hA.nullMeasurableSet (measure_ne_top μ A),
        measure_sdiff (subset_univ A) hA.nullMeasurableSet (measure_ne_top ν A), huniv, hμν]
    · -- tex: 可算加法性より，互いに素な可算合併についても一致する
      intro A hA hdisj
      refine ⟨MeasurableSet.iUnion fun n => (hA n).1, ?_⟩
      rw [measure_iUnion hdisj (fun n => (hA n).1), measure_iUnion hdisj (fun n => (hA n).1)]
      exact tsum_congr fun n => (hA n).2
  -- tex: 𝒞 ⊆ D
  have hCD : 𝒞 ⊆ D := fun A hA =>
    ⟨by rw [hm]; exact MeasurableSpace.measurableSet_generateFrom hA, hCeq A hA⟩
  -- tex: Dynkin の定理（thm:meas-pi-lambda）から結論を得る
  refine Measure.ext fun A hA => ?_
  exact (pi_lambda 𝒞 D hC hD hCD A (by rw [← hm]; exact hA)).2

variable [MeasurableSpace Ω]

/-- **[tex: rem:meas-dirac]** Dirac 測度 `δ_x(A) = 1_A(x)` は確率測度である。 -/
theorem dirac_spec (x : Ω) :
    IsProbabilityMeasure (Measure.dirac x) ∧
    ∀ A, MeasurableSet A → Measure.dirac x A = A.indicator 1 x := by
  -- tex: 互いに素な可測集合族では x を含む集合は高々一つなので，A ↦ 1_A(x) は可算加法的
  have countable_additive : ∀ A : ℕ → Set Ω, (∀ n, MeasurableSet (A n)) → Pairwise (fun i j => Disjoint (A i) (A j)) →
      (⋃ n, A n).indicator (1 : Ω → ℝ≥0∞) x = ∑' n, (A n).indicator 1 x := by
    intro A hA hd
    rw [← Measure.dirac_apply' x (MeasurableSet.iUnion hA), measure_iUnion hd hA]
    exact tsum_congr fun n => Measure.dirac_apply' x (hA n)
  -- tex: 1_Ω(x) = 1
  have total : (univ : Set Ω).indicator (1 : Ω → ℝ≥0∞) x = 1 := by simp
  exact ⟨inferInstance, fun A hA => Measure.dirac_apply' x hA⟩

/-- **[tex: def:meas-indicator]** `μ` が確率測度で `A` が可測のとき `∫ 1_A dμ = μ(A)`。 -/
theorem integral_indicatorOne (μ : Measure Ω) [IsProbabilityMeasure μ] {A : Set Ω}
    (hA : MeasurableSet A) : ∫ x, indicatorOne A x ∂μ = (μ A).toReal := by
  change ∫ x, A.indicator 1 x ∂μ = _
  rw [integral_indicator_one hA]
  rfl

/-- **[tex: thm:meas-mct]**（既知）単調収束定理。 -/
theorem mct (μ : Measure Ω) (f : ℕ → Ω → ℝ≥0∞) (F : Ω → ℝ≥0∞) (hf : ∀ n, Measurable (f n))
    (hmono : ∀ x, Monotone (fun n => f n x))
    (hlim : ∀ x, Tendsto (fun n => f n x) atTop (𝓝 (F x))) :
    Tendsto (fun n => ∫⁻ x, f n x ∂μ) atTop (𝓝 (∫⁻ x, F x ∂μ)) := by
  exact lintegral_tendsto_of_tendsto_of_monotone (fun n => (hf n).aemeasurable)
    (ae_of_all _ hmono) (ae_of_all _ hlim)

/-- **[tex: thm:meas-bounded-convergence]** 有界収束定理。 -/
theorem bounded_convergence (μ : Measure Ω) [IsFiniteMeasure μ] (f : ℕ → Ω → ℝ) (F : Ω → ℝ)
    (hf : ∀ n, Measurable (f n)) (hlim : ∀ x, Tendsto (fun n => f n x) atTop (𝓝 (F x)))
    (M : ℝ) (hM : ∀ n x, |f n x| ≤ M) :
    Measurable F ∧ Tendsto (fun n => ∫ x, f n x ∂μ) atTop (𝓝 (∫ x, F x ∂μ)) := by
  -- tex: f は可測関数列の各点極限だから可測である
  have hF : Measurable F := measurable_of_tendsto_metrizable hf (tendsto_pi_nhds.2 hlim)
  refine ⟨hF, ?_⟩
  -- 極限も |F| ≤ M をみたす
  have hFM : ∀ x, |F x| ≤ M := fun x =>
    le_of_tendsto' ((continuous_abs.tendsto _).comp (hlim x)) (fun n => hM n x)
  have h2M : ∀ k x, |f k x - F x| ≤ 2 * M := fun k x => by
    have h1 := abs_le.1 (hM k x)
    have h2 := abs_le.1 (hFM x)
    exact abs_le.2 ⟨by linarith, by linarith⟩
  -- tex: g_n(x) := sup_{k ≥ n} |f_k(x) - f(x)|（k = n + j と書く）
  let g : ℕ → Ω → ℝ := fun n x => ⨆ j : ℕ, |f (n + j) x - F x|
  have _hbdd : ∀ n x, BddAbove (range fun j : ℕ => |f (n + j) x - F x|) := fun n x =>
    ⟨2 * M, by rintro _ ⟨j, rfl⟩; exact h2M _ x⟩
  -- tex: g_n は可算個の可測関数の sup だから可測
  have hgm : ∀ n, Measurable (g n) := fun n =>
    Measurable.iSup fun j => continuous_abs.measurable.comp ((hf (n + j)).sub hF)
  -- tex: |f_n - f| ≤ g_n
  have hfg : ∀ n x, |f n x - F x| ≤ g n x := fun n x =>
    le_ciSup_of_le (_hbdd n x) 0 (by simp)
  -- tex: g_n は単調減少
  have hganti : ∀ x, Antitone (fun n => g n x) := fun x n m hnm =>
    ciSup_le fun j => le_ciSup_of_le (_hbdd n x) (m - n + j)
      (by rw [show n + (m - n + j) = m + j by omega])
  -- tex: g_n ≤ 2M
  have hg2M : ∀ n x, g n x ≤ 2 * M := fun n x => ciSup_le fun j => h2M _ x
  -- tex: 各点収束から g_n(x) → 0
  have hg0 : ∀ x, Tendsto (fun n => g n x) atTop (𝓝 0) := by
    intro x
    rw [Metric.tendsto_atTop]
    intro ε hε
    obtain ⟨N, hN⟩ := Metric.tendsto_atTop.1 (hlim x) (ε / 2) (by linarith)
    refine ⟨N, fun n hn => ?_⟩
    have hle : g n x ≤ ε / 2 := ciSup_le fun j => by
      have := hN (n + j) (by omega)
      rw [Real.dist_eq] at this
      exact this.le
    have hnn : 0 ≤ g n x := (abs_nonneg _).trans (hfg n x)
    rw [Real.dist_eq, sub_zero, abs_of_nonneg hnn]
    linarith
  -- tex: h_n := 2M - g_n は非負可測かつ単調増加で h_n ↑ 2M。単調収束定理（thm:meas-mct）を適用
  have _hmct : Tendsto (fun n => ∫⁻ x, ENNReal.ofReal (2 * M - g n x) ∂μ) atTop
      (𝓝 (∫⁻ _, ENNReal.ofReal (2 * M) ∂μ)) :=
    mct μ (fun n x => ENNReal.ofReal (2 * M - g n x)) (fun _ => ENNReal.ofReal (2 * M))
    (fun n => ENNReal.measurable_ofReal.comp (measurable_const.sub (hgm n)))
    (fun x n m hnm => ENNReal.ofReal_le_ofReal (sub_le_sub_left (hganti x hnm) _))
    (fun x => by
      have := ENNReal.tendsto_ofReal ((tendsto_const_nhds (x := 2 * M)).sub (hg0 x))
      rwa [sub_zero] at this)
  -- 実数値の積分に直す（μ(𝒳) < ∞ より ∫ 2M dμ は有限）
  have _hint : ∀ n, Integrable (f n) μ := fun n =>
    Integrable.of_bound (hf n).aestronglyMeasurable M
      (ae_of_all _ fun x => by rw [Real.norm_eq_abs]; exact hM n x)
  have _hFint : Integrable F μ := Integrable.of_bound hF.aestronglyMeasurable M
      (ae_of_all _ fun x => by rw [Real.norm_eq_abs]; exact hFM x)
  have _hgint : ∀ n, Integrable (g n) μ := fun n =>
    Integrable.of_bound (hgm n).aestronglyMeasurable (2 * M) (ae_of_all _ fun x => by
      rw [Real.norm_eq_abs, abs_of_nonneg ((abs_nonneg _).trans (hfg n x))]; exact hg2M n x)
  have hh : Tendsto (fun n => ∫ x, (2 * M - g n x) ∂μ) atTop (𝓝 (∫ _, 2 * M ∂μ)) := by
    have hfin : ∫⁻ _, ENNReal.ofReal (2 * M) ∂μ ≠ ⊤ := by
      rw [lintegral_const]; exact ENNReal.mul_ne_top ENNReal.ofReal_ne_top (measure_ne_top μ _)
    have e1 : ∀ n, ∫ x, (2 * M - g n x) ∂μ = (∫⁻ x, ENNReal.ofReal (2 * M - g n x) ∂μ).toReal :=
      fun n => integral_eq_lintegral_of_nonneg_ae
        (ae_of_all _ fun x => sub_nonneg.2 (hg2M n x))
        (measurable_const.sub (hgm n)).aestronglyMeasurable
    by_cases hM0 : 0 ≤ M
    · have e2 : ∫ _, 2 * M ∂μ = (∫⁻ _, ENNReal.ofReal (2 * M) ∂μ).toReal :=
        integral_eq_lintegral_of_nonneg_ae (ae_of_all _ fun _ => (by linarith : (0 : ℝ) ≤ 2 * M))
          aestronglyMeasurable_const
      simp_rw [e1, e2]
      exact (ENNReal.tendsto_toReal hfin).comp _hmct
    · -- M < 0 なら Ω は空で，すべての積分は 0
      have hemp : IsEmpty Ω := ⟨fun x => hM0 ((abs_nonneg _).trans (hM 0 x))⟩
      simp [integral_of_isEmpty]
  -- tex: ∫ g_n = 2M μ(𝒳) - ∫ h_n → 0
  have hgt : Tendsto (fun n => ∫ x, g n x ∂μ) atTop (𝓝 0) := by
    have e : ∀ n, ∫ x, g n x ∂μ = ∫ _, 2 * M ∂μ - ∫ x, (2 * M - g n x) ∂μ := fun n => by
      rw [integral_sub (integrable_const _) (_hgint n)]; ring
    simp_rw [e]
    have := (tendsto_const_nhds (x := ∫ _, 2 * M ∂μ)).sub hh
    rwa [sub_self] at this
  -- tex: |∫ f_n - ∫ f| ≤ ∫ |f_n - f| ≤ ∫ g_n → 0
  rw [tendsto_iff_dist_tendsto_zero]
  refine squeeze_zero (fun n => dist_nonneg) (fun n => ?_) hgt
  rw [Real.dist_eq, ← integral_sub (_hint n) _hFint]
  exact (abs_integral_le_integral_abs).trans
    (integral_mono (_hint n |>.sub _hFint).abs (_hgint n) (fun x => hfg n x))

end

end Wasserstein
