import Wasserstein.Defs

/-!
# 付録 §実数・距離空間の基本概念（tex: `foundations/00_preliminaries.tex`）

本形式化は実数・距離空間・可測性の基本概念に Mathlib の定義を使う。ここでは tex の定義を
文面どおりに Lean で書き（`…Tex`），Mathlib の定義と一致することを示す（`…_iff`）。
tex の主張は文面どおりの定義から生成する（`lean/TexGen`）。
-/

open Set Filter Topology MeasureTheory

universe u

namespace Wasserstein

/-! ## 実数の上限・下限 -/

section Real

/-- **[tex: def:meas-sup-inf] の上界**。 -/
def IsUpperBoundTex (A : Set ℝ) (M : ℝ) : Prop := ∀ a ∈ A, a ≤ M

/-- **[tex: def:meas-sup-inf] の上に有界**。 -/
def BddAboveTex (A : Set ℝ) : Prop := ∃ M : ℝ, IsUpperBoundTex A M

/-- **[tex: def:meas-sup-inf] の上限**：上界のうち最小のもの。 -/
def IsSupTex (A : Set ℝ) (s : ℝ) : Prop :=
  IsUpperBoundTex A s ∧ ∀ M : ℝ, IsUpperBoundTex A M → s ≤ M

/-- **[tex: def:meas-sup-inf] の下界**。 -/
def IsLowerBoundTex (A : Set ℝ) (m : ℝ) : Prop := ∀ a ∈ A, m ≤ a

/-- **[tex: def:meas-sup-inf] の下に有界**。 -/
def BddBelowTex (A : Set ℝ) : Prop := ∃ m : ℝ, IsLowerBoundTex A m

/-- **[tex: def:meas-sup-inf] の下限**：下界のうち最大のもの。 -/
def IsInfTex (A : Set ℝ) (s : ℝ) : Prop :=
  IsLowerBoundTex A s ∧ ∀ m : ℝ, IsLowerBoundTex A m → m ≤ s

theorem bddAboveTex_iff (A : Set ℝ) : BddAboveTex A ↔ BddAbove A :=
  ⟨fun ⟨M, h⟩ => ⟨M, fun _ ha => h _ ha⟩, fun ⟨M, h⟩ => ⟨M, fun _ ha => h ha⟩⟩

theorem bddBelowTex_iff (A : Set ℝ) : BddBelowTex A ↔ BddBelow A :=
  ⟨fun ⟨m, h⟩ => ⟨m, fun _ ha => h _ ha⟩, fun ⟨m, h⟩ => ⟨m, fun _ ha => h ha⟩⟩

theorem isSupTex_iff (A : Set ℝ) (s : ℝ) : IsSupTex A s ↔ IsLUB A s :=
  ⟨fun ⟨h1, h2⟩ => ⟨fun _ ha => h1 _ ha, fun M hM => h2 M fun _ ha => hM ha⟩,
    fun ⟨h1, h2⟩ => ⟨fun _ ha => h1 ha, fun M hM => h2 fun _ ha => hM _ ha⟩⟩

theorem isInfTex_iff (A : Set ℝ) (s : ℝ) : IsInfTex A s ↔ IsGLB A s :=
  ⟨fun ⟨h1, h2⟩ => ⟨fun _ ha => h1 _ ha, fun m hm => h2 m fun _ ha => hm ha⟩,
    fun ⟨h1, h2⟩ => ⟨fun _ ha => h1 ha, fun m hm => h2 fun _ ha => hm _ ha⟩⟩

/-- **[tex: def:meas-sup-inf]**（既知・実数の連続性公理）空でなく上に有界な集合には上限がただ一つ存在する。 -/
theorem sup_exists {A : Set ℝ} (hne : A.Nonempty) (hA : BddAboveTex A) : ∃! s : ℝ, IsSupTex A s := by
  have hb := (bddAboveTex_iff A).1 hA
  refine ⟨sSup A, (isSupTex_iff A _).2 (isLUB_csSup hne hb), fun t ht => ?_⟩
  exact ((isSupTex_iff A t).1 ht).unique (isLUB_csSup hne hb)

/-- **[tex: def:meas-sup-inf]**（既知・実数の連続性公理）空でなく下に有界な集合には下限がただ一つ存在する。 -/
theorem inf_exists {A : Set ℝ} (hne : A.Nonempty) (hA : BddBelowTex A) : ∃! s : ℝ, IsInfTex A s := by
  have hb := (bddBelowTex_iff A).1 hA
  refine ⟨sInf A, (isInfTex_iff A _).2 (isGLB_csInf hne hb), fun t ht => ?_⟩
  exact ((isInfTex_iff A t).1 ht).unique (isGLB_csInf hne hb)

/-- 実数の集合の上限は `[-∞, +∞]` でも上限。 -/
private theorem ereal_isLUB {A : Set ℝ} {s : ℝ} (hne : A.Nonempty) (h : IsLUB A s) :
    IsLUB ((↑) '' A : Set EReal) (s : EReal) := by
  refine ⟨?_, fun b hb => ?_⟩
  · rintro _ ⟨a, ha, rfl⟩; exact EReal.coe_le_coe_iff.2 (h.1 ha)
  · induction b using EReal.rec with
    | bot => obtain ⟨a, ha⟩ := hne; exact absurd (hb ⟨a, ha, rfl⟩) (by simp)
    | coe r => exact EReal.coe_le_coe_iff.2 (h.2 fun a ha => EReal.coe_le_coe_iff.1 (hb ⟨a, ha, rfl⟩))
    | top => exact le_top

/-- 実数の集合の下限は `[-∞, +∞]` でも下限。 -/
private theorem ereal_isGLB {A : Set ℝ} {s : ℝ} (hne : A.Nonempty) (h : IsGLB A s) :
    IsGLB ((↑) '' A : Set EReal) (s : EReal) := by
  refine ⟨?_, fun b hb => ?_⟩
  · rintro _ ⟨a, ha, rfl⟩; exact EReal.coe_le_coe_iff.2 (h.1 ha)
  · induction b using EReal.rec with
    | bot => exact bot_le
    | coe r => exact EReal.coe_le_coe_iff.2 (h.2 fun a ha => EReal.coe_le_coe_iff.1 (hb ⟨a, ha, rfl⟩))
    | top => obtain ⟨a, ha⟩ := hne; exact absurd (hb ⟨a, ha, rfl⟩) (by simp)

/-- **[tex: def:meas-sup-inf]** 上限 `sup A`（値は `[-∞, +∞]`）。 -/
noncomputable def supTex (A : Set ℝ) : EReal := sSup ((↑) '' A)

/-- **[tex: def:meas-sup-inf]** 下限 `inf A`（値は `[-∞, +∞]`）。 -/
noncomputable def infTex (A : Set ℝ) : EReal := sInf ((↑) '' A)

/-- **[tex: def:meas-sup-inf]** 上限の約束：上限が存在すればその値，上に有界でなければ `+∞`，空集合なら `-∞`。 -/
theorem supTex_spec (A : Set ℝ) :
    (∀ s : ℝ, IsSupTex A s → supTex A = s) ∧ (¬ BddAboveTex A → supTex A = ⊤) ∧
    supTex ∅ = ⊥ := by
  refine ⟨fun s hs => ?_, fun hA => ?_, by simp [supTex]⟩
  · have hlub := (isSupTex_iff A s).1 hs
    have hne : A.Nonempty := by
      by_contra h
      rw [not_nonempty_iff_eq_empty] at h
      subst h
      have := hlub.2 (show s - 1 ∈ upperBounds (∅ : Set ℝ) by simp)
      linarith
    rw [supTex, (ereal_isLUB hne hlub).sSup_eq]
  · rw [bddAboveTex_iff] at hA
    rw [supTex, EReal.eq_top_iff_forall_lt]
    intro M
    obtain ⟨a, ha, hMa⟩ := not_bddAbove_iff.1 hA M
    exact lt_of_lt_of_le (EReal.coe_lt_coe_iff.2 hMa) (le_sSup ⟨a, ha, rfl⟩)

/-- **[tex: def:meas-sup-inf]** 下限の約束：下限が存在すればその値，下に有界でなければ `-∞`，空集合なら `+∞`。 -/
theorem infTex_spec (A : Set ℝ) :
    (∀ s : ℝ, IsInfTex A s → infTex A = s) ∧ (¬ BddBelowTex A → infTex A = ⊥) ∧
    infTex ∅ = ⊤ := by
  refine ⟨fun s hs => ?_, fun hA => ?_, by simp [infTex]⟩
  · have hglb := (isInfTex_iff A s).1 hs
    have hne : A.Nonempty := by
      by_contra h
      rw [not_nonempty_iff_eq_empty] at h
      subst h
      have := hglb.2 (show s + 1 ∈ lowerBounds (∅ : Set ℝ) by simp)
      linarith
    rw [infTex, (ereal_isGLB hne hglb).sInf_eq]
  · rw [bddBelowTex_iff] at hA
    rw [infTex, EReal.eq_bot_iff_forall_lt]
    intro M
    obtain ⟨a, ha, haM⟩ := not_bddBelow_iff.1 hA M
    exact lt_of_le_of_lt (sInf_le ⟨a, ha, rfl⟩) (EReal.coe_lt_coe_iff.2 haM)

/-- **[tex: def:meas-limsup]** 上極限 `limsup_{k→∞} a_k := inf_n sup_{k ≥ n} a_k`（値は `[-∞, +∞]`）。 -/
noncomputable def limsupTex (a : ℕ → ℝ) : EReal := ⨅ n : ℕ, ⨆ k ≥ n, (a k : EReal)

/-- **[tex: def:meas-limsup]** 下極限 `liminf_{k→∞} a_k := sup_n inf_{k ≥ n} a_k`（値は `[-∞, +∞]`）。 -/
noncomputable def liminfTex (a : ℕ → ℝ) : EReal := ⨆ n : ℕ, ⨅ k ≥ n, (a k : EReal)

theorem limsupTex_eq (a : ℕ → ℝ) : limsupTex a = limsup (fun k => (a k : EReal)) atTop :=
  (limsup_eq_iInf_iSup_of_nat).symm

theorem liminfTex_eq (a : ℕ → ℝ) : liminfTex a = liminf (fun k => (a k : EReal)) atTop :=
  (liminf_eq_iSup_iInf_of_nat).symm

/-- **[tex: def:meas-limsup]**（既知・微積分の標準的事実）上極限と下極限の基本性質。 -/
theorem limsup_spec (a b : ℕ → ℝ) :
    liminfTex a ≤ limsupTex a ∧
    (∀ c : ℝ, (liminfTex a = c ∧ limsupTex a = c) ↔ Tendsto a atTop (𝓝 c)) ∧
    ((∀ k, a k ≤ b k) → liminfTex a ≤ liminfTex b) := by
  refine ⟨?_, fun c => ?_, fun h => ?_⟩
  · rw [limsupTex_eq, liminfTex_eq]
    exact liminf_le_limsup
  · rw [limsupTex_eq, liminfTex_eq, ← EReal.tendsto_coe]
    exact ⟨fun ⟨h1, h2⟩ => tendsto_of_liminf_eq_limsup h1 h2,
      fun h => ⟨h.liminf_eq, h.limsup_eq⟩⟩
  · rw [liminfTex_eq, liminfTex_eq]
    exact liminf_le_liminf (Eventually.of_forall fun k => EReal.coe_le_coe_iff.2 (h k))

/-- **[tex: rem:meas-real-facts]**（既知・微積分の標準的事実）`ℝ` の完備性と `t ↦ t^p` の単調性・凸性。 -/
theorem real_facts :
    CompleteSpace ℝ ∧
    ∀ p : ℝ, 1 ≤ p →
      MonotoneOn (fun t : ℝ => t ^ p) (Ici 0) ∧ ConvexOn ℝ (Ici 0) (fun t : ℝ => t ^ p) ∧
      ∀ a b : ℝ, 0 ≤ a → 0 ≤ b → ((a + b) / 2) ^ p ≤ (a ^ p + b ^ p) / 2 := by
  refine ⟨inferInstance, fun p hp => ⟨?_, convexOn_rpow hp, fun a b ha hb => ?_⟩⟩
  · intro s hs t _ hst
    exact Real.rpow_le_rpow hs hst (by linarith)
  · have h := (convexOn_rpow hp).2 (mem_Ici.2 ha) (mem_Ici.2 hb)
      (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num)
    simp only [smul_eq_mul] at h
    calc ((a + b) / 2) ^ p = (1 / 2 * a + 1 / 2 * b) ^ p := by ring_nf
      _ ≤ 1 / 2 * a ^ p + 1 / 2 * b ^ p := h
      _ = (a ^ p + b ^ p) / 2 := by ring

end Real

/-! ## 距離空間 -/

section Metric

/-- **[tex: def:meas-metric-space]** 距離の公理（値の非負性を含む）。 -/
def IsMetricTex {M : Type*} (d : M × M → ℝ) : Prop :=
  (∀ x y, 0 ≤ d (x, y)) ∧ (∀ x y, d (x, y) = 0 ↔ x = y) ∧ (∀ x y, d (x, y) = d (y, x)) ∧
  ∀ x y z, d (x, z) ≤ d (x, y) + d (y, z)

/-- **[tex: def:meas-metric-space]** Mathlib の距離空間の距離は，tex の距離の公理をみたす。 -/
theorem isMetricTex_dist {X : Type*} [MetricSpace X] :
    IsMetricTex (fun z : X × X => dist z.1 z.2) :=
  ⟨fun _ _ => dist_nonneg, fun _ _ => dist_eq_zero, fun _ _ => dist_comm _ _,
    fun _ _ _ => dist_triangle _ _ _⟩

/-- **[tex: def:meas-metric-space]** 逆に，tex の距離の公理をみたす関数は Mathlib の距離空間の距離を定める。 -/
theorem exists_metricSpace_of_isMetricTex {M : Type*} {d : M × M → ℝ} (hd : IsMetricTex d) :
    ∃ m : MetricSpace M, ∀ x y, m.dist x y = d (x, y) := by
  obtain ⟨h0, heq, hsymm, htri⟩ := hd
  exact ⟨{ dist := fun x y => d (x, y)
           dist_self := fun x => (heq x x).2 rfl
           dist_comm := hsymm
           dist_triangle := htri
           eq_of_dist_eq_zero := fun h => (heq _ _).1 h
           edist_dist := fun _ _ => rfl }, fun _ _ => rfl⟩

variable {X : Type*} [MetricSpace X]

/-- **[tex: def:meas-open-ball]** 開球 `B_r(x) := {y | d(x,y) < r}`。 -/
def ballTex (x : X) (r : ℝ) : Set X := {y | dist x y < r}

/-- **[tex: def:meas-open-ball] の開集合**。 -/
def IsOpenTex (U : Set X) : Prop := ∀ x ∈ U, ∃ r : ℝ, 0 < r ∧ ballTex x r ⊆ U

/-- **[tex: def:meas-open-ball] の閉集合**：補集合が開集合。 -/
def IsClosedTex (F : Set X) : Prop := IsOpenTex Fᶜ

theorem ballTex_eq (x : X) (r : ℝ) : ballTex x r = Metric.ball x r := by
  ext y; simp [ballTex, Metric.mem_ball, dist_comm]

theorem isOpenTex_iff (U : Set X) : IsOpenTex U ↔ IsOpen U := by
  rw [Metric.isOpen_iff]
  simp only [IsOpenTex, ballTex_eq, gt_iff_lt]

theorem isClosedTex_iff (F : Set X) : IsClosedTex F ↔ IsClosed F := by
  rw [IsClosedTex, isOpenTex_iff, isOpen_compl_iff]

/-- **[tex: def:meas-continuous-compact] の連続**：開集合の逆像が開集合。 -/
def ContinuousTex {Y : Type*} [MetricSpace Y] (T : X → Y) : Prop :=
  ∀ V : Set Y, IsOpenTex V → IsOpenTex (T ⁻¹' V)

theorem continuousTex_iff {Y : Type*} [MetricSpace Y] (T : X → Y) : ContinuousTex T ↔ Continuous T := by
  rw [continuous_def]
  simp only [ContinuousTex, isOpenTex_iff]

/-- **[tex: def:meas-continuous-compact] の compact**：任意の開被覆から有限部分被覆が取れる。 -/
def IsCompactTex {X : Type u} [MetricSpace X] (K : Set X) : Prop :=
  ∀ (I : Type u) (U : I → Set X), (∀ i, IsOpenTex (U i)) → K ⊆ ⋃ i, U i →
    ∃ s : Finset I, K ⊆ ⋃ i ∈ s, U i

theorem isCompactTex_iff {X : Type u} [MetricSpace X] (K : Set X) : IsCompactTex K ↔ IsCompact K := by
  rw [isCompact_iff_finite_subcover]
  simp only [IsCompactTex, isOpenTex_iff]

/-- **[tex: def:meas-polish] の稠密**。 -/
def DenseTex (D : Set X) : Prop := ∀ x : X, ∀ r : ℝ, 0 < r → (ballTex x r ∩ D).Nonempty

/-- **[tex: def:meas-polish] の可分**：可算な稠密部分集合が存在する。 -/
def SeparableTex (X : Type*) [MetricSpace X] : Prop := ∃ D : Set X, D.Countable ∧ DenseTex D

/-- **[tex: def:meas-polish] の Cauchy 列**。 -/
def CauchySeqTex (x : ℕ → X) : Prop :=
  ∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ m n : ℕ, m ≥ N ∧ n ≥ N → dist (x m) (x n) < ε

/-- **[tex: def:meas-polish] の完備**：すべての Cauchy 列が収束する。 -/
def CompleteTex (X : Type*) [MetricSpace X] : Prop :=
  ∀ x : ℕ → X, CauchySeqTex x → ∃ y : X, Tendsto (fun n => x n) atTop (𝓝 y)

/-- **[tex: def:meas-polish] の Polish 空間**：完備かつ可分。 -/
def PolishTex (X : Type*) [MetricSpace X] : Prop := CompleteTex X ∧ SeparableTex X

theorem denseTex_iff (D : Set X) : DenseTex D ↔ Dense D := by
  rw [Metric.dense_iff]
  simp only [DenseTex, ballTex_eq, gt_iff_lt]

theorem separableTex_iff : SeparableTex X ↔ TopologicalSpace.SeparableSpace X := by
  simp only [SeparableTex, denseTex_iff]
  exact ⟨fun ⟨D, hc, hd⟩ => ⟨⟨D, hc, hd⟩⟩, fun h => TopologicalSpace.exists_countable_dense X⟩

theorem cauchySeqTex_iff (x : ℕ → X) : CauchySeqTex x ↔ CauchySeq x := by
  rw [Metric.cauchySeq_iff]
  exact ⟨fun h ε hε => let ⟨N, hN⟩ := h ε hε; ⟨N, fun m hm n hn => hN m n ⟨hm, hn⟩⟩,
    fun h ε hε => let ⟨N, hN⟩ := h ε hε; ⟨N, fun m n hmn => hN m hmn.1 n hmn.2⟩⟩

theorem completeTex_iff : CompleteTex X ↔ CompleteSpace X := by
  simp only [CompleteTex, cauchySeqTex_iff]
  exact ⟨fun h => Metric.complete_of_cauchySeq_tendsto h,
    fun _ x hx => cauchySeq_tendsto_of_complete hx⟩

theorem polishTex_iff :
    PolishTex X ↔ CompleteSpace X ∧ TopologicalSpace.SeparableSpace X := by
  rw [PolishTex, completeTex_iff, separableTex_iff]

/-- **[tex: rem:meas-compact-facts]**（既知）compact 集合は閉集合。 -/
theorem compact_closed {K : Set X} (hK : IsCompact K) : IsClosed K := hK.isClosed

/-- **[tex: rem:meas-compact-facts]**（既知）compact 集合の閉部分集合は compact。 -/
theorem compact_closed_subset {K F : Set X} (hK : IsCompact K) (hF : IsClosed F) (hFK : F ⊆ K) :
    IsCompact F := hK.of_isClosed_subset hF hFK

/-- **[tex: rem:meas-compact-facts]**（既知）二つの compact 集合の合併は compact。 -/
theorem compact_union {K L : Set X} (hK : IsCompact K) (hL : IsCompact L) : IsCompact (K ∪ L) :=
  hK.union hL

/-- **[tex: rem:meas-compact-facts]**（既知）二つの compact 集合の直積は compact。 -/
theorem compact_prod {Y : Type*} [MetricSpace Y] {K : Set X} {L : Set Y} (hK : IsCompact K)
    (hL : IsCompact L) : IsCompact (K ×ˢ L) := hK.prod hL

/-- **[tex: rem:meas-compact-facts]**（既知）空でない compact 集合上の連続関数は最大値と最小値をとる。 -/
theorem compact_extreme {K : Set X} (hK : IsCompact K) (hne : K.Nonempty) (f : X → ℝ)
    (hf : ContinuousOn f K) : ∃ x ∈ K, ∃ y ∈ K, ∀ z ∈ K, f x ≤ f z ∧ f z ≤ f y := by
  obtain ⟨x, hx, hmin⟩ := hK.exists_isMinOn hne hf
  obtain ⟨y, hy, hmax⟩ := hK.exists_isMaxOn hne hf
  exact ⟨x, hx, y, hy, fun z hz => ⟨hmin hz, hmax hz⟩⟩

/-- **[tex: rem:meas-compact-facts]**（既知）compact 距離空間上の連続関数は一様連続。 -/
theorem compact_uniform [CompactSpace X] (f : X → ℝ) (hf : Continuous f) :
    ∀ ε : ℝ, 0 < ε → ∃ δ : ℝ, 0 < δ ∧ ∀ x y : X, dist x y < δ → |f x - f y| < ε := by
  intro ε hε
  obtain ⟨δ, hδ, h⟩ := Metric.uniformContinuous_iff.1 (CompactSpace.uniformContinuous_of_continuous hf) ε hε
  exact ⟨δ, hδ, fun x y hxy => by simpa [Real.dist_eq] using h hxy⟩

/-- **[tex: rem:meas-compact-facts]**（既知）compact であることと点列 compact であることは同値。 -/
theorem compact_iff_seq (K : Set X) :
    IsCompact K ↔ ∀ x : ℕ → X, (∀ n, x n ∈ K) →
      ∃ y ∈ K, ∃ φ : ℕ → ℕ, StrictMono φ ∧ Tendsto (fun j => x (φ j)) atTop (𝓝 y) := by
  rw [isCompact_iff_isSeqCompact]
  exact ⟨fun h x hx => let ⟨y, hy, φ, hφ, ht⟩ := h hx; ⟨y, hy, φ, hφ, ht⟩,
    fun h x hx => let ⟨y, hy, φ, hφ, ht⟩ := h x hx; ⟨y, hy, φ, hφ, ht⟩⟩

/-- **[tex: rem:meas-compact-facts]**（既知）compact 距離空間は Polish 空間。 -/
theorem compact_polish [CompactSpace X] :
    CompleteSpace X ∧ TopologicalSpace.SeparableSpace X :=
  ⟨inferInstance, inferInstance⟩

end Metric

/-! ## 可測関数・a.e.・各点収束 -/

section Measurable

/-- **[tex: rem:meas-measurable-ops]**（既知）連続関数は Borel 可測。 -/
theorem continuous_measurable {X Y : Type*} [MetricSpace X] [MeasurableSpace X] [BorelSpace X]
    [MetricSpace Y] [MeasurableSpace Y] [BorelSpace Y] (f : X → Y) (hf : Continuous f) :
    Measurable f :=
  hf.measurable

variable {Ω Ω' Ω'' : Type*} [MeasurableSpace Ω] [MeasurableSpace Ω'] [MeasurableSpace Ω'']

/-- **[tex: rem:meas-measurable-ops]**（既知）可測関数どうしの和・積・絶対値，可測写像の合成は可測。 -/
theorem measurable_ops (f g : Ω → ℝ) (hf : Measurable f) (hg : Measurable g)
    (T : Ω → Ω') (S : Ω' → Ω'') (hT : Measurable T) (hS : Measurable S) :
    Measurable (fun x => f x + g x) ∧ Measurable (fun x => f x * g x) ∧
    Measurable (fun x => |f x|) ∧ Measurable (S ∘ T) :=
  ⟨hf.add hg, hf.mul hg, hf.abs, hS.comp hT⟩

/-- **[tex: rem:meas-measurable-ops]**（既知）可測関数列の上限・下限・各点極限は可測。 -/
theorem measurable_seq (fs : ℕ → Ω → ℝ) (hf : ∀ n, Measurable (fs n)) :
    Measurable (fun x => ⨆ n, (fs n x : EReal)) ∧ Measurable (fun x => ⨅ n, (fs n x : EReal)) ∧
    ∀ f : Ω → ℝ, (∀ x, Tendsto (fun n => fs n x) atTop (𝓝 (f x))) → Measurable f :=
  ⟨Measurable.iSup fun n => (hf n).coe_real_ereal, Measurable.iInf fun n => (hf n).coe_real_ereal,
    fun _ h => measurable_of_tendsto_metrizable hf (tendsto_pi_nhds.2 h)⟩

/-- **[tex: rem:meas-measurable-ops] の非負単関数**：可測集合の指示関数の非負線形結合。 -/
def IsSimpleTex (s : Ω → ENNReal) : Prop :=
  ∃ (m : ℕ) (c : ℕ → ENNReal) (A : ℕ → Set Ω), (∀ i, MeasurableSet (A i)) ∧
    ∀ x, s x = ∑ i ∈ Finset.range m, c i * (A i).indicator 1 x

/-- Mathlib の単関数は tex の非負単関数。 -/
theorem isSimpleTex_of_simpleFunc (g : SimpleFunc Ω ENNReal) : IsSimpleTex (g : Ω → ENNReal) := by
  classical
  let vs := g.range.toList
  refine ⟨vs.length, fun i => vs.getD i 0, fun i => g ⁻¹' {vs.getD i 0},
    fun i => g.measurableSet_preimage _, fun x => ?_⟩
  have hnd : vs.Nodup := Finset.nodup_toList _
  have hmem : g x ∈ vs := Finset.mem_toList.2 (g.mem_range_self x)
  obtain ⟨j, hj, hjx⟩ := List.getElem_of_mem hmem
  rw [Finset.sum_eq_single j]
  · have hv : vs.getD j 0 = g x := by rw [List.getD_eq_getElem _ _ hj, hjx]
    have hx : x ∈ g ⁻¹' {vs.getD j 0} := by rw [mem_preimage, mem_singleton_iff, hv]
    rw [Set.indicator_of_mem hx]
    show g x = vs.getD j 0 * 1
    rw [hv, mul_one]
  · intro i hi hij
    simp only [Set.indicator, mem_preimage, mem_singleton_iff, Pi.one_apply]
    split_ifs with h
    · exfalso
      have hi' : i < vs.length := Finset.mem_range.1 hi
      rw [List.getD_eq_getElem _ _ hi'] at h
      exact hij ((List.Nodup.getElem_inj_iff hnd).1 (h.symm.trans hjx.symm))
    · simp
  · intro hj'; exact absurd (Finset.mem_range.2 hj) hj'

/-- **[tex: rem:meas-measurable-ops]**（既知）非負可測関数は非負単関数の単調増加列の各点極限。 -/
theorem simple_approx (f : Ω → ENNReal) (hf : Measurable f) :
    ∃ s : ℕ → Ω → ENNReal, (∀ n, IsSimpleTex (s n)) ∧ (∀ x, Monotone (fun n => s n x)) ∧
      ∀ x, Tendsto (fun n => s n x) atTop (𝓝 (f x)) :=
  ⟨fun n => SimpleFunc.eapprox f n, fun n => isSimpleTex_of_simpleFunc _,
    fun x _ _ h => SimpleFunc.monotone_eapprox f h x, fun x => SimpleFunc.tendsto_eapprox hf x⟩

/-- **[tex: def:meas-ae]** 性質 `P` が `μ`-a.e. に成り立つ：外では `P` が成り立つ零集合 `N ∈ 𝒜` が存在する。 -/
def AETex (μ : Measure Ω) (P : Ω → Prop) : Prop :=
  ∃ N : Set Ω, MeasurableSet N ∧ μ N = 0 ∧ ∀ ω, ω ∉ N → P ω

/-- **[tex: def:meas-ae]** tex の a.e. は Mathlib の `∀ᵐ` と一致する。 -/
theorem aeTex_iff (μ : Measure Ω) (P : Ω → Prop) : AETex μ P ↔ ∀ᵐ ω ∂μ, P ω := by
  rw [ae_iff]
  constructor
  · rintro ⟨N, -, hN, h⟩
    exact measure_mono_null (fun ω hω => by_contra fun h' => hω (h ω h')) hN
  · intro h
    obtain ⟨N, hsub, hN, h0⟩ := exists_measurable_superset_of_null h
    exact ⟨N, hN, h0, fun ω hω => by_contra fun h' => hω (hsub h')⟩

/-- **[tex: def:meas-pointwise-convergence] の各点収束**。 -/
def PointwiseTex {X : Type*} (fs : ℕ → X → ℝ) (f : X → ℝ) : Prop :=
  ∀ x, Tendsto (fun n => fs n x) atTop (𝓝 (f x))

/-- **[tex: def:meas-pointwise-convergence] の単調減少な各点収束** `f_n ↓ f`。 -/
def MonoDecTex {X : Type*} (fs : ℕ → X → ℝ) (f : X → ℝ) : Prop :=
  PointwiseTex fs f ∧ ∀ x, Antitone (fun n => fs n x)

/-- **[tex: def:meas-pointwise-convergence] の単調増加な各点収束** `f_n ↑ f`。 -/
def MonoIncTex {X : Type*} (fs : ℕ → X → ℝ) (f : X → ℝ) : Prop :=
  PointwiseTex fs f ∧ ∀ x, Monotone (fun n => fs n x)

end Measurable

end Wasserstein
