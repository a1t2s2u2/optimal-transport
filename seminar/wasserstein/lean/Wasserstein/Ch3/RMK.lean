import Wasserstein.Ch3.RadonNikodym

/-!
# 第3章 §Riesz–Markov–Kakutani の表現定理（tex: `main/02_disintegration.tex`）
-/

open MeasureTheory Set Filter Topology
open scoped ENNReal NNReal

namespace Wasserstein

/-- **[tex: thm:meas-riesz-representation]** Riesz–Markov–Kakutani の表現定理（正の汎関数の場合；北別府 Thm 5.2.5）。 -/
theorem riesz_markov_kakutani {K : Type*} [MetricSpace K] [CompactSpace K] [Nonempty K]
    [MeasurableSpace K] [BorelSpace K]
    (L : C(K, ℝ) →ₗ[ℝ] ℝ) (hpos : ∀ f : C(K, ℝ), (∀ x, 0 ≤ f x) → 0 ≤ L f) (h1 : L 1 = 1) :
    ∃! μ : Measure K, IsProbabilityMeasure μ ∧ ∀ f : C(K, ℝ), L f = ∫ x, f x ∂μ := by
  -- 正値性から f ≤ g ⇒ L(f) ≤ L(g)
  have hmono : ∀ f g : C(K, ℝ), (∀ x, f x ≤ g x) → L f ≤ L g := fun f g h => by
    have := hpos (g - f) (fun x => by simpa using h x)
    rw [map_sub] at this
    linarith
  -- L(1) = 1 より，|f| ≤ ε ならば |L(f)| ≤ ε
  have hbound : ∀ (f : C(K, ℝ)) (ε : ℝ), (∀ x, |f x| ≤ ε) → |L f| ≤ ε := fun f ε h => by
    have hu := hmono f (ε • 1) (fun x => by simpa using (abs_le.1 (h x)).2)
    have hl := hmono ((-ε) • 1) f (fun x => by simpa using (abs_le.1 (h x)).1)
    rw [map_smul, h1, smul_eq_mul, mul_one] at hu hl
    exact abs_le.2 ⟨hl, hu⟩
  -- 1. 近似する確率測度を作る
  -- r_n := 1/(4(n+1))（n = 0 を避けるため n+1 とする）
  let r : ℕ → ℝ := fun n => 1 / (4 * ((n : ℝ) + 1))
  have hr : ∀ n, 0 < r n := fun n => by simp only [r]; positivity
  -- compact 性により，有限個の点 x_{n,i} の開球 B_{r_n}(x_{n,i}) で K を覆う
  have hcover : ∀ n, ∃ t : Finset K, (univ : Set K) ⊆ ⋃ x ∈ t, Metric.ball x (r n) := fun n =>
    isCompact_univ.elim_finite_subcover (fun x : K => Metric.ball x (r n))
      (fun _ => Metric.isOpen_ball) (fun x _ => mem_iUnion.2 ⟨x, Metric.mem_ball_self (hr n)⟩)
  choose t ht using hcover
  -- ψ_{n,i}(y) := max{r_n - d(y, x_{n,i}), 0}
  obtain ⟨ψ, hψ⟩ : ∃ ψ : ℕ → K → C(K, ℝ), ∀ n x y, ψ n x y = max (r n - dist y x) 0 :=
    ⟨fun n x => ⟨fun y => max (r n - dist y x) 0,
      (continuous_const.sub (continuous_id.dist continuous_const)).max continuous_const⟩,
      fun _ _ _ => rfl⟩
  have hψ0 : ∀ n x y, 0 ≤ ψ n x y := fun n x y => by rw [hψ]; exact le_max_right _ _
  -- 開球による被覆から分母 Σ_j ψ_{n,j} は各点で正
  have hS : ∀ n y, 0 < ∑ x ∈ t n, ψ n x y := by
    intro n y
    obtain ⟨x, hx, hyx⟩ := mem_iUnion₂.1 (ht n (mem_univ y))
    have hpos' : 0 < ψ n x y := by
      rw [hψ]
      exact lt_max_of_lt_left (sub_pos.2 (Metric.mem_ball.1 hyx))
    exact lt_of_lt_of_le hpos' (Finset.single_le_sum (fun i _ => hψ0 n i y) hx)
  -- φ_{n,i} := ψ_{n,i} / Σ_j ψ_{n,j}
  obtain ⟨φ, hφ⟩ : ∃ φ : ℕ → K → C(K, ℝ), ∀ n x y,
      φ n x y = ψ n x y / ∑ i ∈ t n, ψ n i y :=
    ⟨fun n x => ⟨fun y => ψ n x y / ∑ i ∈ t n, ψ n i y,
      (ψ n x).continuous.div (continuous_finsetSum _ fun i _ => (ψ n i).continuous)
        (fun y => (hS n y).ne')⟩, fun _ _ _ => rfl⟩
  -- φ_{n,i} ≥ 0
  have hφ0 : ∀ n x y, 0 ≤ φ n x y := fun n x y => by
    rw [hφ]; exact div_nonneg (hψ0 n x y) (hS n y).le
  -- Σ_i φ_{n,i} = 1
  have hφsum : ∀ n y, ∑ x ∈ t n, φ n x y = 1 := fun n y => by
    simp only [hφ]
    rw [← Finset.sum_div, div_self (hS n y).ne']
  have hsum1 : ∀ n, ∑ x ∈ t n, φ n x = 1 := fun n => by
    ext y
    simpa [FunLike.coe_sum, Finset.sum_apply] using hφsum n y
  -- φ_{n,i}(y) > 0 ならば d(y, x_{n,i}) < r_n
  have hφpos : ∀ n x y, φ n x y ≠ 0 → dist y x < r n := fun n x y h => by
    by_contra hge
    apply h
    rw [hφ, hψ, max_eq_right (by linarith [not_lt.1 hge]), zero_div]
  -- μ_n := Σ_i L(φ_{n,i}) δ_{x_{n,i}}
  obtain ⟨μs, hμn⟩ : ∃ μs : ℕ → Measure K,
      ∀ n, μs n = ∑ x ∈ t n, ENNReal.ofReal (L (φ n x)) • Measure.dirac x := ⟨_, fun _ => rfl⟩
  -- 各係数は非負で，その和は L(Σ_i φ_{n,i}) = L(1) = 1 なので μ_n ∈ 𝒫(K)
  have hprob : ∀ n, IsProbabilityMeasure (μs n) := fun n => ⟨by
    rw [hμn]
    simp only [FunLike.coe_sum, Finset.sum_apply, smul_apply, measure_univ,
      smul_eq_mul, mul_one]
    rw [← ENNReal.ofReal_sum_of_nonneg (fun x _ => hpos _ (hφ0 n x)), ← map_sum, hsum1 n, h1,
      ENNReal.ofReal_one]⟩
  -- ∫ f dμ_n = Σ_i L(φ_{n,i}) f(x_{n,i})
  have hint : ∀ n (f : C(K, ℝ)), ∫ y, f y ∂(μs n) = ∑ x ∈ t n, L (φ n x) * f x := by
    intro n f
    rw [hμn, integral_finsetSum_measure (fun x _ =>
      (integrable_dirac eNorm_lt_top).smul_measure ENNReal.ofReal_ne_top)]
    refine Finset.sum_congr rfl fun x _ => ?_
    rw [integral_smul_measure, integral_dirac, ENNReal.toReal_ofReal (hpos _ (hφ0 n x)),
      smul_eq_mul]
  -- 2. 積分が L(f) に近づくことを示す
  have hconv : ∀ f : C(K, ℝ), Tendsto (fun n => ∫ y, f y ∂(μs n)) atTop (𝓝 (L f)) := by
    intro f
    rw [Metric.tendsto_atTop]
    intro ε hε
    -- f は一様連続：d(y,z) < δ ⇒ |f(y) - f(z)| < ε/2
    obtain ⟨δ, hδ, hfδ⟩ := Metric.uniformContinuous_iff.1
      (CompactSpace.uniformContinuous_of_continuous f.continuous) (ε / 2) (by positivity)
    obtain ⟨N, hN⟩ := exists_nat_gt (1 / δ)
    refine ⟨N, fun n hn => ?_⟩
    -- n ≥ N ならば r_n < δ
    have hrn : r n < δ := by
      have hn' : (N : ℝ) ≤ n := Nat.cast_le.2 hn
      have h4 : 1 / δ < 4 * ((n : ℝ) + 1) := by linarith
      rw [div_lt_iff₀ hδ] at h4
      simp only [r]
      rw [div_lt_iff₀ (by positivity)]
      linarith
    -- φ_{n,i}(y) > 0 となる項だけを見れば |f(y) - Σ_i f(x_{n,i}) φ_{n,i}(y)| ≤ ε/2
    have hg : ∀ y, |f y - ∑ x ∈ t n, f x * φ n x y| ≤ ε / 2 := by
      intro y
      have heq : f y - ∑ x ∈ t n, f x * φ n x y = ∑ x ∈ t n, (f y - f x) * φ n x y := by
        rw [Finset.sum_congr rfl (fun x _ => sub_mul (f y) (f x) (φ n x y)),
          Finset.sum_sub_distrib, ← Finset.mul_sum, hφsum n y, mul_one]
      rw [heq]
      calc |∑ x ∈ t n, (f y - f x) * φ n x y|
          ≤ ∑ x ∈ t n, |(f y - f x) * φ n x y| := Finset.abs_sum_le_sum_abs _ _
        _ ≤ ∑ x ∈ t n, ε / 2 * φ n x y := Finset.sum_le_sum fun x _ => by
            rw [abs_mul, abs_of_nonneg (hφ0 n x y)]
            by_cases h0 : φ n x y = 0
            · rw [h0, mul_zero, mul_zero]
            · have hd := hfδ (lt_trans (hφpos n x y h0) hrn)
              rw [Real.dist_eq] at hd
              exact mul_le_mul_of_nonneg_right hd.le (hφ0 n x y)
        _ = ε / 2 := by rw [← Finset.mul_sum, hφsum n y, mul_one]
    -- 線形性と冒頭の評価より |L(f) - ∫ f dμ_n| ≤ ε/2
    have hL : L f - ∫ y, f y ∂(μs n) = L (f - ∑ x ∈ t n, f x • φ n x) := by
      rw [hint, map_sub, map_sum]
      congr 1
      refine Finset.sum_congr rfl fun x _ => ?_
      rw [map_smul, smul_eq_mul, mul_comm]
    have hb := hbound (f - ∑ x ∈ t n, f x • φ n x) (ε / 2) (fun y => by
      simpa [FunLike.coe_sum, Finset.sum_apply] using hg y)
    rw [← hL] at hb
    rw [Real.dist_eq, abs_sub_comm]
    linarith
  -- 3. Prokhorov の定理で極限を取る
  -- K 自身が compact で μ_n(K) = 1 なので {μ_n} は tight
  have _hF : range μs ⊆ Prob K := by
    rintro _ ⟨n, rfl⟩
    exact hprob n
  have htight : IsTight (range μs) := fun ε _ =>
    ⟨univ, isCompact_univ, fun η _ => by simp⟩
  -- compact 距離空間 K は Polish 空間なので Prokhorov の定理が使える
  obtain ⟨k, hk, μ, hμ, hwc⟩ := (prokhorov (range μs) _hF).2 htight μs
    (fun n => mem_range_self n)
  have : IsProbabilityMeasure μ := hμ
  -- C(K) = C_b(K)
  have hCb : ∀ f : C(K, ℝ), (fun x => f x) ∈ Cb K := fun f =>
    ⟨f.continuous, ‖f‖, fun x => by simpa [Real.norm_eq_abs] using f.norm_coe_le_norm x⟩
  -- 部分列は f に依存せず，L(f) = lim_j ∫ f dμ_{n_j} = ∫ f dμ
  have hrep : ∀ f : C(K, ℝ), L f = ∫ x, f x ∂μ := fun f =>
    tendsto_nhds_unique ((hconv f).comp hk.tendsto_atTop) (hwc _ (hCb f))
  refine ⟨μ, ⟨hμ, hrep⟩, ?_⟩
  -- 4. 一意性：すべての f ∈ C_b(K) の積分が一致するので μ' = μ
  rintro μ' ⟨hμ', hrep'⟩
  have := hμ'
  have same : ∀ g ∈ Cb K, ∫ x, g x ∂μ' = ∫ x, g x ∂μ :=
    fun g hg => (hrep' ⟨g, hg.1⟩).symm.trans (hrep ⟨g, hg.1⟩)
  exact eq_of_integral_Cb μ' μ same

end Wasserstein
