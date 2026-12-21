import Mathlib

/-!
# 定義（tex の定義をそのまま書き写したもの）

tex の定義ブロックを，Mathlib の既存定義で置き換えずに文面どおり定義する。
Mathlib の定義と一致することが必要な箇所では，別途補題で橋渡しする。

## 規約

* 非負関数の積分（値は `[0,∞]`）は `∫⁻`（`lintegral`）で書く。被積分関数が実数値で非負のときは
  `ENNReal.ofReal` を通す。tex の「積分が有限」は `∫⁻ … < ∞` に対応する。
* Polish 空間 `𝒳` は `[MetricSpace X] [CompleteSpace X] [SeparableSpace X]`，
  Borel σ-代数は `[MeasurableSpace X] [BorelSpace X]` で表す。
* 直積 `𝒳 × 𝒴` の距離は Mathlib の `Prod` の距離（max 距離）で，tex の付録と一致する。
-/

open MeasureTheory Set Filter Topology
open scoped ENNReal NNReal

namespace Wasserstein

section Measure

variable {Ω : Type*}

/-- **[tex: def:meas-indicator]** に対応する Mathlib の `Set.indicator` の用法。
`indicatorOne A x = 1`（`x ∈ A`），`0`（`x ∉ A`）。 -/
noncomputable def indicatorOne (A : Set Ω) : Ω → ℝ := A.indicator (fun _ => 1)

/-- **[tex: def:meas-pi-lambda-system] の π-系**：空でなく，共通部分について閉じている集合族。 -/
def IsPiSystemTex (𝒞 : Set (Set Ω)) : Prop :=
  𝒞.Nonempty ∧ ∀ A ∈ 𝒞, ∀ B ∈ 𝒞, A ∩ B ∈ 𝒞

/-- **[tex: def:meas-pi-lambda-system] の λ-系**：全体を含み，補集合と互いに素な可算合併について閉じている。 -/
def IsLambdaSystem (𝒟 : Set (Set Ω)) : Prop :=
  univ ∈ 𝒟 ∧ (∀ A ∈ 𝒟, univ \ A ∈ 𝒟) ∧
    ∀ A : ℕ → Set Ω, (∀ n, A n ∈ 𝒟) → Pairwise (fun m n => Disjoint (A m) (A n)) → (⋃ n, A n) ∈ 𝒟

/-- **[tex: def:meas-absolute-continuity]** 零集合による絶対連続性 `ν ≪ μ`。 -/
def AbsCont {X : Type*} [MeasurableSpace X] (ν μ : Measure X) : Prop :=
  ∀ A, MeasurableSet A → μ A = 0 → ν A = 0

end Measure

section Metric

variable {X : Type*} [MetricSpace X]

/-- **[tex: lem:meas-distance-to-set]** 集合への距離 `d(x,A) := inf_{a∈A} d(x,a)`。 -/
noncomputable def distToSet (x : X) (A : Set X) : ℝ := ⨅ a : A, dist x a

/-- **[tex: lem:meas-distance-to-set]** tex の定義どおり `A` を空でない集合に限った `d(x,A)`。
値は `distToSet x A` と同じ（`distToSetOn_eq`）。`A = ∅` では実数値の下限が `0` になり tex と合わないので除く。 -/
noncomputable def distToSetOn (x : X) (A : Set X) (_hA : A.Nonempty) : ℝ := ⨅ a : A, dist x a

/-- **[tex: lem:meas-distance-to-set]** tex の定義域に限った定義は，形式化で使う定義と一致する。 -/
theorem distToSetOn_eq (x : X) (A : Set X) (hA : A.Nonempty) :
    distToSetOn x A hA = distToSet x A := rfl

/-- **[tex: def:meas-cb]** 有界連続関数の空間 `C_b(𝒳)`。 -/
def Cb (X : Type*) [MetricSpace X] : Set (X → ℝ) :=
  {f | Continuous f ∧ ∃ M : ℝ, ∀ x, |f x| ≤ M}

variable [MeasurableSpace X]

/-- `𝒫(𝒳)`：Borel 確率測度全体。 -/
def Prob (X : Type*) [MeasurableSpace X] : Set (Measure X) :=
  {μ | IsProbabilityMeasure μ}

/-- **[tex: def:meas-weak-convergence]** 確率測度列の弱収束 `η_n ⇀ η`。 -/
def WeakConv [BorelSpace X] (ηs : ℕ → Measure X) (η : Measure X) : Prop :=
  ∀ f ∈ Cb X, Tendsto (fun k => ∫ x, f x ∂(ηs k)) atTop (𝓝 (∫ x, f x ∂η))

/-- **[tex: def:meas-weak-convergence]** tex の定義どおり確率測度に限った弱収束。
値は `WeakConv ηs η` と同じ（`WeakConvOn_iff`）。一般の測度では有界連続関数が可積分とは限らない。 -/
def WeakConvOn [BorelSpace X] (ηs : ℕ → Measure X) [∀ k, IsProbabilityMeasure (ηs k)]
    (η : Measure X) [IsProbabilityMeasure η] : Prop :=
  ∀ f ∈ Cb X, Tendsto (fun k => ∫ x, f x ∂(ηs k)) atTop (𝓝 (∫ x, f x ∂η))

/-- **[tex: def:meas-weak-convergence]** tex の定義域に限った定義は，形式化で使う定義と一致する。 -/
theorem WeakConvOn_iff [BorelSpace X] (ηs : ℕ → Measure X) [∀ k, IsProbabilityMeasure (ηs k)]
    (η : Measure X) [IsProbabilityMeasure η] : WeakConvOn ηs η ↔ WeakConv ηs η := Iff.rfl

/-- **[tex: def:meas-tight]** tight な確率測度族。 -/
def IsTight [BorelSpace X] (ℱ : Set (Measure X)) : Prop :=
  ∀ ε : ℝ, 0 < ε → ∃ K : Set X, IsCompact K ∧ ∀ η ∈ ℱ, η (univ \ K) ≤ ENNReal.ofReal ε

end Metric

section Wasserstein

-- tex は Borel σ-代数を備えた距離空間の上で定義するので，定義の引数にも距離と Borel 性を含める
-- （本体では使わない仮定もある。Lean から生成する tex の「距離空間」「A ∈ 𝓑(𝒳)」はこれに対応する）
set_option linter.unusedVariables false

/-- **[tex: def:wp-p-space]** `x₀` を基点とする `p` 次モーメント `∫ d(x,x₀)^p dμ(x)`。 -/
noncomputable def moment {X : Type*} [MetricSpace X] [MeasurableSpace X] [BorelSpace X]
    (p : ℝ) (x₀ : X) (μ : Measure X) : ℝ≥0∞ :=
  ∫⁻ x, ENNReal.ofReal (dist x x₀ ^ p) ∂μ

/-- **[tex: def:wp-p-space]** 有限 `p` 次モーメントをもつ確率測度全体 `𝒫_p(𝒳)`（基点 `x₀`）。 -/
def Pp {X : Type*} [MetricSpace X] [MeasurableSpace X] [BorelSpace X] (p : ℝ) (x₀ : X) : Set (Measure X) :=
  {μ | IsProbabilityMeasure μ ∧ moment p x₀ μ < ∞}

/-- **[tex: def:wp-p-space]** tex の定義どおり `1 ≤ p` に限った `𝒫_p(𝒳)`。
値は `Pp p x₀` と同じ（`PpOn_eq`）。`p ≤ 0` では `d(x,x₀)^p` の約束が tex と合わないので除く。 -/
def PpOn {X : Type*} [MetricSpace X] [MeasurableSpace X] [BorelSpace X] (p : ℝ) (hp : 1 ≤ p)
    (x₀ : X) : Set (Measure X) :=
  {μ | IsProbabilityMeasure μ ∧ moment p x₀ μ < ∞}

/-- **[tex: def:wp-p-space]** tex の定義域に限った定義は，形式化で使う定義と一致する。 -/
theorem PpOn_eq {X : Type*} [MetricSpace X] [MeasurableSpace X] [BorelSpace X] (p : ℝ) (hp : 1 ≤ p)
    (x₀ : X) : PpOn p hp x₀ = Pp p x₀ := rfl

/-- **[tex: def:wp-coupling]** coupling 全体 `Π(μ,ν)`。 -/
def Couplings {X Y : Type*} [MetricSpace X] [MeasurableSpace X] [BorelSpace X]
    [MetricSpace Y] [MeasurableSpace Y] [BorelSpace Y] (μ : Measure X) (ν : Measure Y) : Set (Measure (X × Y)) :=
  {π | IsProbabilityMeasure π ∧
    (∀ A : Set X, MeasurableSet A → π (A ×ˢ univ) = μ A) ∧
    (∀ B : Set Y, MeasurableSet B → π (univ ×ˢ B) = ν B)}

/-- **[tex: def:wp-coupling]** tex の定義どおり `μ,ν` を確率測度に限った `Π(μ,ν)`。
値は `Couplings μ ν` と同じ（`CouplingsOn_eq`）。 -/
def CouplingsOn {X Y : Type*} [MetricSpace X] [MeasurableSpace X] [BorelSpace X]
    [MetricSpace Y] [MeasurableSpace Y] [BorelSpace Y] (μ : Measure X) [IsProbabilityMeasure μ]
    (ν : Measure Y) [IsProbabilityMeasure ν] : Set (Measure (X × Y)) :=
  {π | IsProbabilityMeasure π ∧
    (∀ A : Set X, MeasurableSet A → π (A ×ˢ univ) = μ A) ∧
    (∀ B : Set Y, MeasurableSet B → π (univ ×ˢ B) = ν B)}

/-- **[tex: def:wp-coupling]** tex の定義域に限った定義は，形式化で使う定義と一致する。 -/
theorem CouplingsOn_eq {X Y : Type*} [MetricSpace X] [MeasurableSpace X] [BorelSpace X]
    [MetricSpace Y] [MeasurableSpace Y] [BorelSpace Y] (μ : Measure X) [IsProbabilityMeasure μ]
    (ν : Measure Y) [IsProbabilityMeasure ν] : CouplingsOn μ ν = Couplings μ ν := rfl

/-- **[tex: def:wp-wasserstein]** 輸送コスト `∫_{𝒳×𝒳} d(x,y)^p dπ(x,y)`。 -/
noncomputable def cost {X : Type*} [MetricSpace X] [MeasurableSpace X] [BorelSpace X]
    (p : ℝ) (π : Measure (X × X)) : ℝ≥0∞ :=
  ∫⁻ z, ENNReal.ofReal (dist z.1 z.2 ^ p) ∂π

/-- **[tex: def:wp-wasserstein]** の下限 `inf_{π∈Π(μ,ν)} (∫ d^p dπ)^{1/p}` を `[0,∞]` で取ったもの。
tex の `W_p(μ,ν)`（実数）は，有限性（`lem:wp-finite`）のもとで `Wp p μ ν` の実数値 `W p μ ν` に等しい。 -/
noncomputable def Wp {X : Type*} [MetricSpace X] [MeasurableSpace X] [BorelSpace X]
    (p : ℝ) (μ ν : Measure X) : ℝ≥0∞ :=
  ⨅ π ∈ Couplings μ ν, cost p π ^ (1 / p)

/-- **[tex: def:wp-wasserstein]** Wasserstein 距離 `W_p(μ,ν)`（実数値）。 -/
noncomputable def W {X : Type*} [MetricSpace X] [MeasurableSpace X] [BorelSpace X]
    (p : ℝ) (μ ν : Measure X) : ℝ := (Wp p μ ν).toReal

/-- **[tex: def:wp-wasserstein]** tex の定義どおり `1 ≤ p` と `μ,ν ∈ 𝒫_p(𝒳)` に限った `W_p(μ,ν)`。
値は `Wp p μ ν` と同じ（`WpOn_eq`）。 -/
noncomputable def WpOn {X : Type*} [MetricSpace X] [MeasurableSpace X] [BorelSpace X]
    (p : ℝ) (hp : 1 ≤ p) (x₀ : X) (μ ν : Measure X) (hμ : μ ∈ Pp p x₀) (hν : ν ∈ Pp p x₀) : ℝ≥0∞ :=
  ⨅ π ∈ Couplings μ ν, cost p π ^ (1 / p)

/-- **[tex: def:wp-wasserstein]** tex の定義域に限った定義は，形式化で使う定義と一致する。 -/
theorem WpOn_eq {X : Type*} [MetricSpace X] [MeasurableSpace X] [BorelSpace X]
    (p : ℝ) (hp : 1 ≤ p) (x₀ : X) (μ ν : Measure X) (hμ : μ ∈ Pp p x₀) (hν : ν ∈ Pp p x₀) :
    WpOn p hp x₀ μ ν hμ hν = Wp p μ ν := rfl

end Wasserstein

end Wasserstein
