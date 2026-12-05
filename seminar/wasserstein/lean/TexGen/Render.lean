import Mathlib

/-!
# Lean の主張から tex の主張を生成する

宣言の型（定理）または本体（定義）を，tex の数式と日本語の定型句に変換する。

* 論理構造：`∀`・`→` は「任意の…に対して」「…ならば」，`∃` は「ある…が存在して」，
  `∧` は列挙または「かつ」に変換する。
* 定数：下の対応表で LaTeX に変換する。**対応表にない定数が現れたら失敗する**ので，
  変換器が黙って意味を落とすことはない。意味を変えうる読み替えは次の三つだけで，いずれも条件を確かめてから行う。
  - `ENNReal.ofReal t` は，`t` が明らかに非負（`d(x,y)^p` など）のときだけ `t` と書く
  - `W`（`Wp` の実数値）は `\Wass_p` と書く。`Wp` が有限なら一致する（`W_isMetric` が有限性も主張する）
  - `MeasurableSet A` は，位相をもつ空間では `A ∈ 𝓑(𝒳)`（定義に `BorelSpace` を含めてある），
    抽象的な可測空間 `(X, Σ)` では `A ∈ Σ` と書く
  - `ENNReal.toReal (μ A)` は，`μ` が有限測度のときだけ `μ(A)` と書く
* 型クラスの仮定は型ごとにまとめ，`MetricSpace`＋`CompleteSpace`＋`SeparableSpace`＋
  `MeasurableSpace`＋`BorelSpace` を「Polish 空間」のように読む。
-/

open Lean Meta Elab Command

namespace TexGen

/-- 末尾の `k` 文字を除く。 -/
def dropR (s : String) (k : Nat) : String := String.ofList (s.toList.take (s.length - k))

/-- 変数名を LaTeX にする（ギリシャ文字・添字・`lam` → `\lambda`）。 -/
partial def texName (n : Name) : String :=
  let s := n.eraseMacroScopes.toString
  -- `πstar` は `π^*`，列を表す `πs`（英字以外の名前に s を付けたもの）は `π`（添字を付けて `π_k` と書く）
  let pre := dropR s 1
  if s.endsWith "star" && s.length > 4 then texName (.mkSimple (dropR s 4)) ++ "^*" else
  if s.endsWith "s" && pre != "" && !(pre.toList.all fun c => c.toNat < 128) then texName (.mkSimple pre) else
  let base := (s.takeWhile (fun c => c != '\'')).toString
  let primes := (s.drop base.length).toString
  let greek : List (String × String) := [
    ("μ", "\\mu"), ("ν", "\\nu"), ("π", "\\pi"), ("σ", "\\sigma"), ("ξ", "\\xi"), ("η", "\\eta"),
    ("ρ", "\\rho"), ("γ", "\\gamma"), ("ε", "\\varepsilon"), ("δ", "\\delta"), ("φ", "\\varphi"),
    ("lam", "\\lambda"), ("x₀", "x_0"),
    ("𝒞", "\\mathcal{C}"), ("𝒟", "\\mathcal{D}"), ("ℱ", "\\mathcal{F}")]
  let base := match greek.lookup base with
    | some t => t
    | none => base.replace "₀" "_0" |>.replace "₁" "_1" |>.replace "₂" "_2"
  base ++ primes

/-- 型変数の名前（`X` → `\mathcal{X}`）。 -/
def spaceName (n : Name) : String :=
  let s := n.eraseMacroScopes.toString
  if s.length == 1 && s.all Char.isUpper && s != "K" then s!"\\mathcal\{{s}}" else s

structure St where
  /-- 直前に列挙した存在の条件（束縛変数について抽象化したもの）と，その位置（列挙の番号）。
  一意性の仮定が同じ条件なら「1 の条件 (a)，(b)」と参照する。 -/
  conds : Array Expr := #[]
  condsItem : Nat := 0
  /-- いま書いている最上位の列挙の番号 -/
  curItem : Nat := 0

abbrev M := StateRefT St MetaM

def fail {α} (msg : String) : M α := throwError m!"TexGen: {msg}"

def letters : Array String := #["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]

/-- 日本語の語句で数式を挟む。数式（`$`）に接する側にだけ空白を入れる。 -/
def wrap (pre mid post : String) : String :=
  let l := if mid.startsWith "$" then " " else ""
  let r := if mid.endsWith "$" then " " else ""
  s!"{pre}{l}{mid}{r}{post}"

/-- 英字・数式で始まる語の前にだけ空白を入れる（「を Polish 空間」「を可測空間」）。 -/
def spaced (w : String) : String :=
  -- 和文（U+3000 以降）以外で始まるなら空白を入れる
  if w.front.toNat < 0x3000 then " " ++ w else w

def hasInt (s : String) : Bool := (s.splitOn "\\int").length > 1

/-- 列挙。`labels` を与えると `\item[(a)]` の形でラベルを明示する。 -/
def enumerate (items : Array String) (labels : Array String := #[]) : String :=
  let its := items.toList.zipIdx.map fun (it, i) =>
    match labels[i]? with
    | some l => s!"  \\item[{l}] {it}\n"
    | none => s!"  \\item {it}\n"
  "\\begin{enumerate}\n" ++ String.join its ++ "\\end{enumerate}"

/-- 連言を並べた配列にする。 -/
partial def conjuncts (e : Expr) : Array Expr :=
  match e.headBeta.getAppFnArgs with
  | (``And, #[a, b]) => #[a] ++ conjuncts b
  | _ => #[e]

/-- 位相をもつ型か（σ-代数を `𝓑(𝒳)` と書くか，抽象的な `Σ` と書くか）。 -/
def isTopological (ty : Expr) : MetaM Bool := do
  try return (← synthInstance? (← mkAppM ``TopologicalSpace #[ty])).isSome
  catch _ => return false

/-- 型を空間の記号にする（`X × Y` → `\mathcal{X}\times\mathcal{Y}`）。
位相をもたない可測空間は Radon–Nikodym の節の記号に合わせて `X` のまま書く。 -/
partial def space (ty : Expr) : M String := do
  let ty ← whnfR ty
  match ty with
  | .fvar id =>
    let n := (← id.getDecl).userName
    if ← isTopological ty then return spaceName n
    let s := n.eraseMacroScopes.toString
    return s.replace "Ω" "\\Omega"
  | _ =>
    match ty.getAppFnArgs with
    | (``Prod, #[a, b]) => return s!"{← space a}\\times {← space b}"
    | (``Real, #[]) => return "\\R"
    | (``Nat, #[]) => return "\\N"
    | (``ENNReal, #[]) => return "[0,\\infty]"
    | (``ContinuousMap, #[α, β, _, _]) =>
      unless (← whnfR β).isConstOf ``Real do fail "実数値でない連続関数の空間"
      return s!"C({← space α})"
    | _ => fail s!"空間として読めない型 {← ppExpr ty}"

/-- 型 `α` の可測集合の族（`𝓑(𝒳)` または `Σ`）。 -/
def sigma (α : Expr) : M String := do
  if ← isTopological α then return s!"\\Borel({← space α})"
  -- 付録の抽象的な測度空間は `(Ω, 𝒜)`，Radon–Nikodym の節は `(X, Σ)`（北別府の記号）
  match ← space α with
  | "\\Omega" => return "\\mathcal{A}"
  | "\\Omega'" => return "\\mathcal{A}'"
  | _ => return "\\Sigma"

/-- `MeasurableSet[m] A` の可測集合の族。`m = generateFrom 𝒞` なら `σ(𝒞)`。 -/
def sigmaOf (α inst : Expr) : M String := do
  if inst.isAppOf ``MeasurableSpace.generateFrom then
    match inst.appArg! with
    | .fvar id => return s!"\\sigma({texName (← id.getDecl).userName})"
    | _ => fail "生成する集合族が変数でない"
  sigma α

/-- `t` が明らかに非負か（`ENNReal.ofReal t` を `t` と書いてよいか）。 -/
partial def obviouslyNonneg (t : Expr) : Bool :=
  match t.headBeta.getAppFnArgs with
  | (``Dist.dist, _) => true
  | (``abs, _) => true
  | (``HPow.hPow, #[_, _, _, _, a, _]) => obviouslyNonneg a
  | _ => false

def isZeroLit (z : Expr) : Bool :=
  match z.getAppFnArgs with
  | (``OfNat.ofNat, #[_, n, _]) => n.rawNatLit? == some 0
  | (``Zero.zero, _) => true
  | _ => false

/-- `∀ x, 0 ≤ f x` なら `f` を返す。 -/
def nonnegFn? (t : Expr) : Option Expr :=
  match t with
  | .forallE _ _ b _ =>
    match b.getAppFnArgs with
    | (``LE.le, #[_, _, z, .app f (.bvar 0)]) => if isZeroLit z && !f.hasLooseBVars then some f else none
    | _ => none
  | _ => none

/-- `t` が非負と分かるか：明らかに非負な形か，文脈に仮定 `0 ≤ t` または `∀ x, 0 ≤ f x`（`t = f a`）がある。 -/
def nonneg (t : Expr) : M Bool := do
  if obviouslyNonneg t then return true
  for d in ← getLCtx do
    if d.isImplementationDetail then continue
    let ty ← instantiateMVars d.type
    if let (``LE.le, #[_, _, z, r]) := ty.getAppFnArgs then
      if isZeroLit z && r == t then return true
    if let (``LT.lt, #[_, _, z, r]) := ty.getAppFnArgs then
      if isZeroLit z && r == t then return true
    if let some f := nonnegFn? ty then
      if let .app g _ := t then
        if g == f then return true
  return false

/-- `f` が有限測度か（`(μ A).toReal` を `μ(A)` と書いてよいか）。 -/
def finiteMeasure (μ : Expr) : MetaM Bool := do
  try return (← synthInstance? (← mkAppM ``MeasureTheory.IsFiniteMeasure #[μ])).isSome
  catch _ => return false

/-- 仮定を局所的に置いて続ける（列挙の後の条件を，前の条件のもとで読む）。 -/
partial def withHyps {α} (hs : List Expr) (k : M α) : M α :=
  match hs with
  | [] => k
  | h :: t => withLocalDeclD `h h fun _ => withHyps t k

mutual

/-- 数式（数式モードの LaTeX）。 -/
partial def math (e : Expr) : M String := do
  let e := e.headBeta
  if let .fvar id := e then return texName (← id.getDecl).userName
  if let some n := e.rawNatLit? then return toString n
  -- 変数の関数適用：測度族 `λ y` は添字 `λ_y`
  if let .fvar fid := e.getAppFn then
    if e.getAppNumArgs == 1 then return ← measureName e
    -- 関数列の値 `f n x` は `f_n(x)`
    if e.getAppNumArgs == 2 then
      let t ← whnfR (← fid.getType)
      if t.isForall && (← whnfR t.bindingDomain!).isConstOf ``Nat then
        let args := e.getAppArgs
        return s!"{texName (← fid.getDecl).userName}_\{{← math args[0]!}}({← math args[1]!})"
    fail s!"変数の多変数適用 {← ppExpr e}"
  match e.getAppFnArgs with
  | (``OfNat.ofNat, #[_, n, _]) => math n
  | (``Top.top, _) => return "\\infty"
  | (``Set.univ, #[α]) => space α
  | (``abs, #[_, _, _, a]) => return s!"\\abs\{{← math a}}"
  | (``Nat.cast, #[_, _, k]) => math k
  | (``Inter.inter, #[_, _, a, b]) => return s!"{← math a}\\cap {← math b}"
  -- 集合の `min`（`A ∩ B` を簡約したもの）は共通部分
  | (``Min.min, #[α, _, a, b]) =>
    unless (← whnfR α).isAppOf ``Set do fail "集合以外の min"
    return s!"{← math a}\\cap {← math b}"
  | (``SDiff.sdiff, #[_, _, a, b]) => return s!"{← math a}\\setminus {← math b}"
  | (``Set.Nonempty, #[_, a]) => return s!"{← math a}\\neq\\emptyset"
  | (``Singleton.singleton, #[_, _, _, a]) => return s!"\\\{{← math a}\\}"
  | (``MeasureTheory.Measure.prod, #[_, _, _, _, μ, ν]) => return s!"{← math μ}\\otimes {← math ν}"
  -- 収束 `a_k → b (k → ∞)`
  | (``Filter.Tendsto, #[_, _, f, l, l']) =>
    unless l.isAppOf ``Filter.atTop do fail "atTop 以外の極限"
    unless l'.isAppOf ``nhds do fail "近傍フィルター以外への収束"
    let .lam n ty body _ := f | fail "収束する列が λ 式でない"
    withLocalDeclD n ty fun k => do
      return s!"{← math (body.instantiate1 k)}\\to {← math l'.appArg!}\\ ({texName n}\\to\\infty)"
  | (``Prod.mk, #[_, _, a, b]) => return s!"({← math a},{← math b})"
  | (``SProd.sprod, #[_, _, _, _, a, b]) => return s!"{← math a}\\times {← math b}"
  | (``HPow.hPow, #[_, _, _, _, a, b]) => return s!"{← atom a}^\{{← math b}}"
  | (``HDiv.hDiv, #[_, _, _, _, a, b]) => return s!"{← math a}/{← atom b}"
  | (``HMul.hMul, #[_, _, _, _, a, b]) => return s!"{← math a}\\,{← math b}"
  | (``HAdd.hAdd, #[_, _, _, _, a, b]) => return s!"{← math a}+{← math b}"
  | (``Eq, #[_, a, b]) => return s!"{← math a}={← math b}"
  | (``Iff, #[a, b]) => return s!"{← math a}\\iff {← math b}"
  | (``LE.le, #[α, _, a, b]) =>
    -- 集合の `≤`（`⊆` を簡約したもの）は包含
    if (← whnfR α).isAppOf ``Set then return s!"{← math a}\\subset {← math b}"
    return s!"{← math a}\\leq {← math b}"
  | (``LT.lt, #[_, _, a, b]) => return s!"{← math a}<{← math b}"
  | (``HasSubset.Subset, #[_, _, a, b]) => return s!"{← math a}\\subset {← math b}"
  | (``Membership.mem, #[_, _, _, s, a]) => return s!"{← math a}\\in {← math s}"
  | (``Not, #[p]) =>
    match p.getAppFnArgs with
    | (``Membership.mem, #[_, _, _, s, a]) => return s!"{← math a}\\notin {← math s}"
    | (``Eq, #[_, a, b]) => return s!"{← math a}\\neq {← math b}"
    | _ => fail s!"否定 {← ppExpr p}"
  | (``Dist.dist, #[_, _, a, b]) => return s!"d({← math a},{← math b})"
  | (``ENNReal.ofReal, #[t]) =>
    if ← nonneg t then math t
    else fail s!"非負と分からない ofReal {← ppExpr t}"
  | (``ENNReal.toReal, #[v]) =>
    match v.getAppFnArgs with
    | (``DFunLike.coe, #[_, _, _, _, μ, _]) =>
      if ← finiteMeasure μ then math v else fail s!"有限と分からない測度の値 {← ppExpr v}"
    | _ => fail s!"toReal {← ppExpr v}"
  | (``Inner.inner, args) => return s!"({← math args[args.size - 2]!},{← math args.back!})"
  | (`Wasserstein.AbsCont, #[_, _, ν, μ]) => return s!"{← math ν}\\ll {← math μ}"
  | (`Wasserstein.Cb, #[α, _]) => return s!"C_b({← space α})"
  | (`Wasserstein.WeakConv, #[_, _, _, _, η, η']) =>
    -- 部分列 `fun j => η (φ j)` は `η_{φ(j)}`，列の変数は `η_k`
    match η with
    | .lam n ty body _ =>
      withLocalDeclD n ty fun j => do return s!"{← math (body.instantiate1 j)}\\weakto {← math η'}"
    | _ => return s!"{← math η}_k\\weakto {← math η'}"
  -- 測度の値 `μ A`，測度族 `λ y`
  | (``DFunLike.coe, #[_, _, _, _, μ, A]) => return s!"{← measureName μ}({← math A})"
  -- 関数への強制 `⇑f` は `f`
  | (``DFunLike.coe, #[_, _, _, _, f]) => math f
  -- 本形式化の定義（Defs.lean）
  | (`Wasserstein.Couplings, #[_, _, _, _, _, _, _, _, μ, ν]) => return s!"\\Couplings({← math μ},{← math ν})"
  | (`Wasserstein.Prob, #[α, _]) => return s!"\\Prob({← space α})"
  | (`Wasserstein.Pp, #[α, _, _, _, p, x₀]) =>
    -- 基点 x₀ を落とさず明示する
    return s!"\\Pp\{{← math p}}({← space α};{← math x₀})"
  | (`Wasserstein.moment, #[α, _, _, _, p, x₀, μ]) =>
    return s!"\\int_\{{← space α}}d(x,{← math x₀})^\{{← math p}}\\,\\d {← math μ}(x)"
  | (`Wasserstein.Wp, #[_, _, _, _, p, μ, ν]) => return s!"\\Wass_\{{← math p}}({← math μ},{← math ν})"
  | (`Wasserstein.W, #[_, _, _, _, p, μ, ν]) => return s!"\\Wass_\{{← math p}}({← math μ},{← math ν})"
  | (`Wasserstein.cost, #[α, _, _, _, p, π]) =>
    return s!"\\int_\{{← space α}\\times {← space α}}d(x,y)^\{{← math p}}\\,\\d {← math π}(x,y)"
  -- 非負関数の積分 `∫⁻ y in B, f y ∂ν`
  | (``MeasureTheory.lintegral, #[_, _, μ, f]) => lintegral μ f
  -- 実数値関数の積分 `∫ x in A, u x ∂μ`
  | (``MeasureTheory.integral, args) => lintegral args[args.size - 2]! args.back!
  -- 像測度 `μ ∘ T⁻¹`
  | (``MeasureTheory.Measure.map, #[_, _, _, _, T, μ]) => return s!"{← atom μ}\\circ {← fnName T}^\{-1}"
  -- 下極限 `liminf_{k→∞}`
  | (``Filter.liminf, #[_, _, _, f, l]) =>
    unless l.isAppOf ``Filter.atTop do fail "atTop 以外の liminf"
    let .lam n ty body _ := f | fail "liminf の中身が λ 式でない"
    withLocalDeclD n ty fun k => do
      return s!"\\liminf_\{{texName n}\\to\\infty}{← math (body.instantiate1 k)}"
  -- 合併・下限 `⋃_{μ ∈ A}`，`inf_{π ∈ Π}`
  | (``Set.iUnion, #[_, _, f]) => bigOp "\\bigcup" e f
  | (``iInf, #[_, _, _, f]) => bigOp "\\inf" e f
  -- 内包表記
  | (``Set.ofPred, #[ty, p]) => setBuilder ty p
  | (c, _) => fail s!"対応表にない定数 {c}（式 {← ppExpr e}）"

/-- 括弧が必要なら付ける。 -/
partial def atom (e : Expr) : M String := do
  let s ← math e
  if e.headBeta.isFVar || e.headBeta.isAppOf ``OfNat.ofNat || e.headBeta.isAppOf ``abs then return s
  else if hasInt s then return s!"\\biggl({s}\\biggr)"
  else return s!"({s})"

/-- 測度（または測度族の値 `λ y`）の名前。 -/
partial def measureName (μ : Expr) : M String := do
  match μ.headBeta with
  | .fvar id => return texName (← id.getDecl).userName
  | .app (.fvar id) y =>
    -- 測度の族は添字（`λ_y`），関数は括弧（`f(x)`）
    let n := texName (← id.getDecl).userName
    let t ← whnfR (← id.getType)
    let cod ← whnfR t.bindingBody!
    if t.isForall && (cod.isAppOf ``MeasureTheory.Measure ||
        ((← whnfR t.bindingDomain!).isConstOf ``Nat && !cod.isConstOf ``Nat && !cod.isConstOf ``Real)) then
      return s!"{n}_\{{← math y}}"
    if let (``Prod.mk, #[_, _, a, b]) := y.getAppFnArgs then return s!"{n}({← math a},{← math b})"
    return s!"{n}({← math y})"
  | μ => atom μ

/-- 写像の名前（座標射影など）。 -/
partial def fnName (f : Expr) : M String := do
  match f.getAppFnArgs with
  | (``Prod.fst, _) => return "\\mathrm{pr}_1"
  | (``Prod.snd, _) => return "\\mathrm{pr}_2"
  | _ => math f

partial def lintegral (μ f : Expr) : M String := do
  let (dom, ν) ← match μ.getAppFnArgs with
    | (``MeasureTheory.Measure.restrict, #[_, _, ν, B]) => pure (some B, ν)
    | _ => pure (none, μ)
  -- η 簡約された被積分関数 `⇑f` は `fun x => f x` に戻す
  let f ← if f.isLambda then pure f else do
    let .forallE _ dom _ _ ← whnfR (← inferType f) | fail "被積分関数が関数でない"
    pure (Expr.lam `x dom (mkApp f (.bvar 0)) .default)
  let .lam n ty body _ := f | fail "被積分関数が λ 式でない"
  withLocalDeclD n ty fun y => do
    let b ← math (body.instantiate1 y)
    let domS ← match dom with
      | some B => math B
      | none => space ty
    return s!"\\int_\{{domS}}{b}\\,\\d {← measureName ν}({texName n})"

/-- `⋃ μ ∈ A, ⋃ ν ∈ B, S` を `\bigcup_{μ ∈ A, ν ∈ B} S` にする（下限も同様）。 -/
partial def bigOp (op : String) (whole f : Expr) : M String := do
  let name := whole.getAppFn.constName!
  let rec go (f : Expr) (subs : Array String) : M String := do
    let .lam n ty body _ := f | fail s!"{op} の中身が λ 式でない"
    withLocalDeclD n ty fun x => do
      let body := body.instantiate1 x
      let subs ← if ← isProp ty then
          -- 直前の束縛変数についての条件 `μ ∈ A` は添字を置き換える
          pure (subs.pop.push (← math ty))
        else pure (subs.push (texName n))
      if body.isAppOf name then
        let f' := body.getAppArgs.back!
        go f' subs
      else
        return s!"{op}_\{{",".intercalate subs.toList}}{← math body}"
  go f #[]

/-- 内包表記 `{z | ∃ x, z = e x}` を `\{e(x) \mid x ∈ 𝒳\}` に，`{z | P z}` を `\{z ∈ T \mid P\}` にする。 -/
partial def setBuilder (ty p : Expr) : M String := do
  let .lam n _ body _ := p | fail "内包表記の中身が λ 式でない"
  withLocalDeclD n ty fun z => do
    let body := body.instantiate1 z
    if let (``Exists, #[α, .lam m _ q _]) := body.getAppFnArgs then
      let ok ← withLocalDeclD m α fun x => do
        let q := q.instantiate1 x
        if let (``Eq, #[_, l, r]) := q.getAppFnArgs then
          if l == z then return some s!"\\\{{← math r}\\mid {texName m}\\in {← space α}\\}"
        return none
      if let some s := ok then return s
    return s!"\\\{{texName n}\\in {← space ty}\\mid {← math body}\\}"

end

/-- 確率測度の族 `(λ_y)_{y ∈ 𝒴}`（`λ_y ∈ 𝒫(𝒳)`），または列 `(π_k)_{k ∈ ℕ}`。 -/
def probFamilyDesc (x : Expr) : M String := do
  let n := texName (← x.fvarId!.getDecl).userName
  let t ← whnfR (← inferType x)
  let .forallE _ a b _ := t | fail "族ではない"
  match b.getAppFnArgs with
  | (``MeasureTheory.Measure, #[α, _]) =>
    if (← whnfR a).isConstOf ``Nat then
      return s!"$\\Prob({← space α})$ の列 $({n}_k)_\{k\\in\\N}$"
    return s!"確率測度の族 $({n}_y)_\{y\\in {← space a}}$（${n}_y\\in\\Prob({← space α})$）"
  | _ => fail "測度の族ではない"

/-- 束縛変数を「`x ∈ 𝒳`」の形で述べる（測度族・集合などは型に応じて）。 -/
def binderDesc (x : Expr) : M String := do
  let n := texName (← x.fvarId!.getDecl).userName
  let ty ← whnfR (← inferType x)
  match ty.getAppFnArgs with
  | (``Set, #[α]) =>
    match (← whnfR α).getAppFnArgs with
    | (``MeasureTheory.Measure, #[β, _]) => return s!"${← space β}$ 上の測度の集合 ${n}$"
    | (``Set, #[β]) => return s!"${← space β}$ の部分集合族 ${n}$"
    | _ => return s!"集合 ${n}\\subset {← space α}$"
  | (``MeasureTheory.Measure, #[α, _]) => return s!"${n}$（${← space α}$ 上の測度）"
  | (``LinearMap, args) => return s!"${n}\\colon {← space args[5]!}\\to {← space args[6]!}$"
  | _ =>
    if ty.isForall then
      let .forallE _ a b _ := ty | unreachable!
      let nat := (← whnfR a).isConstOf ``Nat
      match b.getAppFnArgs with
      | (``MeasureTheory.Measure, #[α, _]) =>
        if nat then return s!"${← space α}$ 上の測度の列 $({n}_k)_\{k\\in\\N}$"
        return s!"測度の族 $({n}_y)_\{y\\in {← space a}}$（${n}_y$ は ${← space α}$ 上の測度）"
      | (``Set, #[α]) =>
        if nat then return s!"${← space α}$ の部分集合の列 $({n}_n)_\{n\\in\\N}$"
        fail s!"束縛変数の型 {← ppExpr ty}"
      | _ =>
        if b.hasLooseBVars then fail s!"束縛変数の型 {← ppExpr ty}"
        return s!"${n}\\colon {← space a}\\to {← space b}$"
    else return s!"${n}\\in {← space ty}$"

/-- `∀ y, IsProbabilityMeasure (v y)` なら `v` を返す（確率測度の族・列）。 -/
def probFamily? (e : Expr) : Option FVarId :=
  match e with
  | .forallE _ _ body _ =>
    match body.getAppFnArgs with
    | (``MeasureTheory.IsProbabilityMeasure, #[_, _, .app (.fvar v) (.bvar 0)]) => some v
    | _ => none
  | _ => none

/-- 数式として書けるなら `$…$`（積分を含むなら別行立て），書けなければ `none`。 -/
def mathProp? (e : Expr) : M (Option String) := do
  try
    let m ← math e
    if hasInt m then return some s!"\n\\[\n  {m}\n\\]\nが成り立つ"
    return some s!"${m}$"
  catch _ => return none

/-- 仮定・束縛の述べ方をまとめるための部品。同じ述語が続くものは主語を並べる。 -/
inductive Part where
  /-- 「`$a,b$ を 述語`」 -/
  | wo (subj : Array String) (pred : String)
  /-- 「`$a,b \in S$`」 -/
  | mem (subj : Array String) (set : String)
  | raw (s : String)

def Part.render : Part → String
  | .wo s p =>
    -- 型の同じ関数は「$f,g\colon X\to\R$」とまとめる
    let tys := s.map fun x => (x.splitOn "\\colon").drop 1
    let names := s.map fun x => (x.splitOn "\\colon").head!
    if s.size > 1 && tys.all (fun t => !t.isEmpty && t == tys[0]!) then
      s!"${",".intercalate names.toList}\\colon{"\\colon".intercalate tys[0]!}$ を{spaced p}"
    else s!"${",".intercalate s.toList}$ を{spaced p}"
  | .mem s S => s!"${",".intercalate s.toList}\\in {S}$"
  | .raw s => s

/-- 隣り合う同じ述語の部品をまとめる。 -/
def groupParts (ps : Array Part) : Array Part := Id.run do
  let mut out : Array Part := #[]
  for p in ps do
    match out.back?, p with
    | some (.wo s q), .wo t r => if q == r then out := out.pop.push (.wo (s ++ t) q) else out := out.push p
    | some (.mem s q), .mem t r => if q == r then out := out.pop.push (.mem (s ++ t) q) else out := out.push p
    | _, _ => out := out.push p
  return out

def renderParts (ps : Array Part) : String :=
  "，".intercalate ((groupParts ps).toList.map Part.render)

/-- 述語として定義した性質（「`ℱ` は tight」「`𝒞` は π-系」）の語と対象。 -/
def predicate? (e : Expr) : Option (String × Expr) :=
  match e.getAppFnArgs with
  | (`Wasserstein.IsTight, args) => some ("tight", args.back!)
  | (`Wasserstein.IsPiSystemTex, args) => some ("$\\pi$-系", args.back!)
  | (`Wasserstein.IsLambdaSystem, args) => some ("$\\lambda$-系", args.back!)
  | _ => none

/-- 列 `fun n => a n` についての性質（「`(a_n)_{n∈ℕ}` は単調増加」）。 -/
def seqProp (f : Expr) (w : String) : M String := do
  let .lam n ty body _ := f | fail "列が λ 式でない"
  withLocalDeclD n ty fun k => do
    return s!"$({← math (body.instantiate1 k)})_\{{texName n}\\in\\N}$ は{w}"

/-- 「Borel 可測」（位相をもつ空間の上）または「可測」。 -/
def measWord (α : Expr) : M String := do
  if ← isTopological α then return " Borel 可測" else return "可測"

/-- `ae μ` の `μ`。 -/
def aeMeasure (l : Expr) : M String := do
  unless l.isAppOf ``MeasureTheory.ae do fail s!"a.e. 以外のフィルター {← ppExpr l}"
  math l.appArg!

mutual

/-- 命題（日本語の文）。`top` のときは連言を列挙にする。 -/
partial def prop (e : Expr) (top := false) : M String := do
  let e := e.headBeta
  match e.getAppFnArgs with
  | (``And, _) =>
    if top then
      let mut its := #[]
      for c in conjuncts e do
        modify fun st => { st with curItem := its.size + 1 }
        its := its.push (← prop c)
      return enumerate its
    let its ← (conjuncts e).mapM (prop ·)
    -- 入れ子の列挙は (a)，(b)，… で番号と区別する
    if its.size > 2 then return enumerate its letters
    else return "，かつ".intercalate its.toList
  | (``Exists, #[_, .lam n ty body _]) => existsProp false n ty body
  | (``ExistsUnique, #[_, .lam n ty body _]) => existsProp true n ty body
  | (``MeasureTheory.IsProbabilityMeasure, #[_, _, μ]) =>
    let m ← if μ.isAppOf ``MeasureTheory.Measure.prod then math μ else measureName μ
    return s!"${m}$ は確率測度"
  | (``Continuous, args) => return s!"${← math args.back!}$ は連続"
  | (``Measurable, #[_, _, _, _, f]) =>
    match f.headBeta with
    | .lam n ty body _ =>
      withLocalDeclD n ty fun y => do
        return s!"${texName n}\\mapsto {← math (body.instantiate1 y)}$ は{← measWord ty}"
    | f =>
      let .forallE _ a _ _ ← whnfR (← inferType f) | fail "可測性の対象が関数でない"
      return s!"${← math f}$ は{← measWord a}"
  | (``MeasureTheory.Integrable, args) =>
    return s!"${← math args[args.size - 2]!}$ は ${← math args.back!}$-可積分"
  | (``Filter.EventuallyEq, #[_, _, l, f, g]) =>
    return s!"${← math f}={← math g}$ が ${← aeMeasure l}$-a.e. に成り立つ"
  | (``Filter.Eventually, #[_, p, l]) =>
    let .lam n ty body _ := p | fail "a.e. の中身が λ 式でない"
    let μ ← aeMeasure l
    withLocalDeclD n ty fun x => do
      return s!"${μ}$-a.e. ${texName n}\\in {← space ty}$ に対して {← prop (body.instantiate1 x)}"
  | (``Iff, #[a, b]) =>
    match ← mathProp? e with
    | some s => return s
    | none => return s!"次は同値である．\n{enumerate #[← prop a, ← prop b]}"
  | (``Monotone, #[_, _, _, _, f]) => seqProp f "単調増加"
  | (``Antitone, #[_, _, _, _, f]) => seqProp f "単調減少"
  | (``StrictMono, #[_, _, _, _, f]) => return s!"${← math f}$ は狭義単調増加"
  | (``IsCompact, #[_, _, K]) => return s!"${← math K}$ は compact"
  | (``Pairwise, #[_, r]) =>
    -- `Pairwise (fun m n => Disjoint (A m) (A n))`：集合列が互いに素
    let .lam _ _ (.lam _ _ d _) _ := r | fail "Pairwise の中身が λ 式でない"
    match d.getAppFnArgs with
    | (``Disjoint, #[_, _, _, .app (.fvar A) (.bvar 1), .app (.fvar A') (.bvar 0)]) =>
      unless A == A' do fail "Pairwise の列が一致しない"
      return s!"$({texName (← A.getDecl).userName}_n)_\{n\\in\\N}$ は互いに素"
    | _ => fail s!"Pairwise {← ppExpr r}"
  | (``MeasurableSet, #[α, inst, A]) => return s!"${← math A}\\in {← sigmaOf α inst}$"
  | _ =>
    if let some f := nonnegFn? e then return s!"${← math f}\\geq 0$"
    if let some (w, x) := predicate? e then return s!"${← math x}$ は{spaced w}"
    if e.isForall then return ← forallChain e
    match ← mathProp? e with
    | some s => return s
    | none => fail s!"命題として読めない {← ppExpr e}"

/-- 「ある …」（`uniq` なら「ただ一つの …」）が存在する。 -/
partial def existsProp (uniq : Bool) (n : Name) (ty body : Expr) : M String :=
  withLocalDeclD n ty fun x => do
    let body := body.instantiate1 x
    let q := if uniq then "ただ一つの" else "ある"
    let exist := if uniq then "がただ一つ存在する．" else "が存在する．"
    match body.getAppFnArgs with
    | (``And, #[m, rest]) =>
      if m.isAppOf ``Membership.mem && m.getAppArgs.back! == x then
        return s!"{q} ${← math m}$ が存在して，{← prop rest}"
      let cs := conjuncts body
      -- 先頭の `∀ y, IsProbabilityMeasure (x y)` は「確率測度の族」として束縛の述べ方に吸収し，
      -- 残りの条件を (a)，(b)，… と列挙して記録する
      if probFamily? cs[0]! == some x.fvarId! then
        let rest := cs.extract 1 cs.size
        let its ← rest.mapM (prop ·)
        let st ← get
        set { st with conds := ← rest.mapM (mkLambdaFVars #[x] ·), condsItem := st.curItem }
        return s!"{wrap "次をみたす" (← probFamilyDesc x) exist}\n{enumerate its letters}"
      -- 先頭の `IsProbabilityMeasure x` は「ある x ∈ 𝒫(T)」に吸収する
      if let (``MeasureTheory.IsProbabilityMeasure, #[α, _, .fvar a]) := cs[0]!.getAppFnArgs then
        if a == x.fvarId! then
          let rest ← (cs.extract 1 cs.size).mapM (prop ·)
          return s!"{q} ${← math x}\\in\\Prob({← space α})$ が存在して，{"，かつ".intercalate rest.toList}"
      -- 先頭の `MeasurableSet x` は束縛の述べ方に吸収する（「ある N ∈ 𝓑(𝒴) が存在して」）
      if let (``MeasurableSet, #[α, _, A]) := cs[0]!.getAppFnArgs then
        if A == x then
          let rest ← (cs.extract 1 cs.size).mapM (prop ·)
          return s!"{q} ${← math x}\\in {← sigma α}$ が存在して，{"，かつ".intercalate rest.toList}"
      -- 先頭の `IsCompact K` は「ある compact 集合 K ⊂ 𝒳」，`StrictMono φ` は「ある狭義単調増加な φ」に吸収する
      if let (``IsCompact, #[α, _, K]) := cs[0]!.getAppFnArgs then
        if K == x then
          let rest ← (cs.extract 1 cs.size).mapM (prop ·)
          return s!"{q} compact 集合 ${← math x}\\subset {← space α}$ が存在して，{"，かつ".intercalate rest.toList}"
      if let (``StrictMono, #[_, _, _, _, φ]) := cs[0]!.getAppFnArgs then
        if φ == x then
          let rest ← (cs.extract 1 cs.size).mapM (prop ·)
          return s!"{q}狭義単調増加な {← binderDesc x} が存在して，{"，かつ".intercalate rest.toList}"
      if cs.size > 2 then
        -- 条件を記録し（一意性の仮定から参照する），後の条件は前の条件のもとで読む
        let st ← get
        set { st with conds := ← cs.mapM (mkLambdaFVars #[x] ·), condsItem := st.curItem }
        let mut its := #[]
        for i in [:cs.size] do
          its := its.push (← withHyps (cs.extract 0 i).toList (prop cs[i]!))
        return s!"{wrap "次をみたす" (← binderDesc x) exist}\n{enumerate its letters}"
      return s!"{wrap q (← binderDesc x) "が存在して，"}{← prop body}"
    | _ => return s!"{wrap q (← binderDesc x) "が存在して，"}{← prop body}"

/-- `∀ x₁ … xₙ, H₁ → … → Hₘ → C` を「任意の…に対して，…ならば，C」にする。
束縛変数の直後の仮定 `MeasurableSet x`，`x ∉ N`，`x ∈ S` は束縛の述べ方に吸収する。 -/
partial def forallChain (e : Expr) : M String :=
  forallTelescope e fun xs body => do
    -- 「任意の g に対して，g が (a)，…，(d) をみたすならば」：仮定が記録した存在の条件の先頭部分と一致する
    let st ← get
    let datas ← xs.filterM fun x => return !(← isProp (← inferType x))
    let hyps ← xs.filterM fun x => do isProp (← inferType x)
    if datas.size == 1 && 0 < hyps.size && hyps.size ≤ st.conds.size then
      let b := datas[0]!
      let ok ← (List.range hyps.size).allM fun i => do
        return (← instantiateMVars (st.conds[i]!.beta #[b])) == (← inferType hyps[i]!)
      if ok then
        let refs := "，".intercalate ((List.range hyps.size).map (letters[·]!))
        let pre := if st.condsItem != st.curItem then s!" {st.condsItem} の" else ""
        return s!"{wrap "任意の" (← binderDesc b) "に対して，"}${← math b}$ が{pre}条件 {refs} をみたすならば，{← prop body}"
    let mut vars : Array Expr := #[]
    let mut prem : Array Expr := #[]
    let mut absorbed : Std.HashMap FVarId Part := {}
    for x in xs do
      let t ← inferType x
      if !(← isProp t) then vars := vars.push x; continue
      -- 束縛変数についての仮定を吸収する
      let fresh (a : FVarId) := vars.any (· == .fvar a) && !absorbed.contains a
      if let some v := probFamily? t then
        if fresh v then absorbed := absorbed.insert v (.raw (← probFamilyDesc (.fvar v))); continue
      -- `∀ k, η k ∈ ℱ`：「ℱ の元の列 (η_k)」
      if let .forallE k _ (b@(.app (.app (.app (.app (.app (.const ``Membership.mem _) _) _) _) S) (.app (.fvar v) (.bvar 0)))) _ := t then
        if fresh v && !S.hasLooseBVars then
          let _ := b
          let i := texName k
          absorbed := absorbed.insert v (.raw s!"${← math S}$ の元の列 $({texName (← v.getDecl).userName}_{i})_\{{i}\\in\\N}$"); continue
      match t.getAppFnArgs with
      | (``MeasurableSet, #[α, inst, .fvar a]) =>
        if fresh a then absorbed := absorbed.insert a (.mem #[texName (← a.getDecl).userName] (← sigmaOf α inst)); continue
      | (``LT.lt, #[_, _, z, .fvar a]) =>
        if fresh a && isZeroLit z then absorbed := absorbed.insert a (.raw s!"${texName (← a.getDecl).userName}>0$"); continue
      | (``Measurable, #[_, _, _, _, .fvar a]) =>
        if fresh a then absorbed := absorbed.insert a (.raw s!"可測関数 {← binderDesc (.fvar a)}"); continue
      | (``Membership.mem, #[_, _, _, S, .fvar a]) =>
        if fresh a then absorbed := absorbed.insert a (.mem #[texName (← a.getDecl).userName] (← math S)); continue
      | (``Not, #[m]) =>
        if let (``Membership.mem, #[_, _, _, _, .fvar a]) := m.getAppFnArgs then
          if fresh a then absorbed := absorbed.insert a (.raw s!"${← math t}$"); continue
      | _ => pure ()
      prem := prem.push t
    -- 確率測度の族が二つ並ぶときは「確率測度の族 (λ_y), (λ'_y)」とまとめる
    let fams ← vars.filterM fun v => do
      return absorbed.contains v.fvarId! && (← whnfR (← inferType v)).isForall
    let famTypes ← fams.mapM fun v => inferType v
    let merge := fams.size == 2 && famTypes[0]! == famTypes[1]!
    let mut parts : Array Part := #[]
    for v in vars do
      match absorbed[v.fvarId!]? with
      | some p =>
        if merge && fams.contains v then
          if v == fams[0]! then
            let t ← whnfR (← inferType v)
            let .forallE _ a b _ := t | pure ()
            let ns ← fams.mapM fun f => return texName (← f.fvarId!.getDecl).userName
            let α := b.getAppArgs[0]!
            parts := parts.push (.raw s!"確率測度の族 $({ns[0]!}_y)_\{y\\in {← space a}}$，$({ns[1]!}_y)_\{y\\in {← space a}}$（${ns[0]!}_y,{ns[1]!}_y\\in\\Prob({← space α})$）")
        else parts := parts.push p
      | none => parts := parts.push (.raw (← binderDesc v))
    let concl ← prop body
    let concl := if concl.startsWith "\\begin{enumerate}" then s!"次が成り立つ．\n{concl}" else concl
    let descs := renderParts parts
    let head := if parts.isEmpty then "" else wrap "任意の" descs "に対して，"
    if prem.isEmpty then return head ++ concl
    -- 後半の仮定が前半の仮定の変数の置き換え（λ ↦ λ'）なら「ともに」でまとめる
    if prem.size % 2 == 0 then
      let k := prem.size / 2
      for a in vars do
        for b in vars do
          if a == b then continue
          let ok := (List.range k).all fun i =>
            !prem[i]!.containsFVar b.fvarId! &&
            prem[k + i]! == prem[i]!.replaceFVar a b
          if ok then
            -- 記録した存在の条件と同じなら番号で参照する
            let st ← get
            let same ← if st.conds.size == k then
                (List.range k).allM fun i => do
                  return (← instantiateMVars (st.conds[i]!.beta #[a])) == prem[i]!
              else pure false
            if same then
              let refs := "，".intercalate ((List.range k).map (letters[·]!))
              return s!"{head}${← math a}$ と ${← math b}$ がともに {st.condsItem} の条件 {refs} をみたすならば，{concl}"
            let items ← (prem.extract 0 k).mapM (prop ·)
            return s!"{head}${← math a}$ と ${← math b}$ がともに次をみたすとする．\n{enumerate items}\nこのとき，{concl}"
    if prem.size == 1 then
      let h ← prop prem[0]!
      return s!"{head}{h}{if h.back == '$' then " " else ""}ならば，{concl}"
    return s!"{head}次がすべて成り立つとする．\n{enumerate (← prem.mapM (prop ·))}\nこのとき，{concl}"

end

/-- 型変数の型クラス仮定を空間の種類として読む。対応表にない組合せは失敗する。 -/
def spaceKind (cs : Array Name) : M String := do
  let has (c : Name) := cs.contains c
  let only (xs : List Name) := cs.size == xs.length && xs.all has
  if cs.isEmpty then return "集合"
  if only [``MetricSpace, ``CompleteSpace, ``TopologicalSpace.SeparableSpace, ``MeasurableSpace,
      ``BorelSpace] then return "Polish 空間"
  if only [``MetricSpace, ``TopologicalSpace.SeparableSpace, ``MeasurableSpace, ``BorelSpace] then
    return "可分距離空間"
  if only [``MetricSpace, ``MeasurableSpace, ``BorelSpace] then return "距離空間"
  if only [``MetricSpace, ``MeasurableSpace] then return "σ-代数を備えた距離空間"
  if only [``MetricSpace] then return "距離空間"
  if only [``MeasurableSpace] then return "可測空間"
  if only [``NormedAddCommGroup, `RealInner, ``CompleteSpace] then return "実 Hilbert 空間"
  if only [``MetricSpace, ``CompactSpace, ``Nonempty, ``MeasurableSpace, ``BorelSpace] then
    return "空でない compact 距離空間"
  fail s!"空間の仮定の組合せ {cs}"

/-- 仮定 `∀ B, MeasurableSet B → ν B = …`（測度 `ν` を Borel 集合上の値で定める）なら `ν` を返す。 -/
def definingHyp? (t : Expr) : Option FVarId :=
  match t with
  | .forallE _ _ (.forallE _ h eq _) _ =>
    match h.getAppFnArgs, eq.getAppFnArgs with
    | (``MeasurableSet, #[_, _, .bvar 0]), (``Eq, #[_, lhs, _]) =>
      match lhs.getAppFnArgs with
      | (``DFunLike.coe, #[_, _, _, _, .fvar ν, .bvar 1]) => some ν
      | _ => none
    | _, _ => none
  | _ => none

/-- 定める仮定を「`ν` を `ν(B) = …`（`B ∈ 𝓑(𝒴)`）で定まる `𝒴` 上の測度」と読む。 -/
def definingDesc (ν : FVarId) (t : Expr) : M String := do
  let .forallE n ty (.forallE _ _ eq _) _ := t | fail "定める仮定ではない"
  withLocalDeclD n ty fun B => do
    -- `MeasurableSet B →` の下なので，仮定の束縛（使われない）を外してから `B` を代入する
    let e := (eq.lowerLooseBVars 1 1).instantiate1 B
    let α ← match (← whnfR ty).getAppFnArgs with
      | (``Set, #[α]) => pure α
      | _ => fail "集合ではない"
    let νn := texName (← ν.getDecl).userName
    return s!"${νn}$ を\n\\[\n  {← math e}\\qquad({← math B}\\in {← sigma α})\n\\]\nで定まる ${← space α}$ 上の測度"

/-- 仮定 `∀ A, MeasurableSet A → P A`（`P` は式）を別行立てで述べる。 -/
def displayHyp? (t : Expr) : Bool :=
  match t with
  | .forallE _ _ (.forallE _ h body _) _ =>
    h.isAppOf ``MeasurableSet && h.appArg! == .bvar 0 && !body.hasLooseBVar 0 && !body.isForall
  | _ => false

def displayDesc (t : Expr) : M String := do
  let .forallE n ty (.forallE _ _ body _) _ := t | fail "別行立ての仮定ではない"
  withLocalDeclD n ty fun A => do
    let e := (body.lowerLooseBVars 1 1).instantiate1 A
    let α ← match (← whnfR ty).getAppFnArgs with
      | (``Set, #[α]) => pure α
      | _ => fail "集合ではない"
    return s!"{← math e}\\qquad({← math A}\\in {← sigma α})"

/-- 仮定の並びの述べ方：宣言（「$X$ を…」），条件（∀ を含めば列挙），別行立ての条件。 -/
structure Hyp where
  /-- 宣言と条件を元の順に。条件には ∀ を含むかを添える -/
  parts : Array (Part × Option Bool) := #[]
  displays : Array String := #[]

def Hyp.add (h : Hyp) (p : Part) : Hyp := { h with parts := h.parts.push (p, none) }

/-- 束縛の並び（定理の仮定・定義の引数）を述べ方にまとめる。 -/
def binderParts (xs : Array Expr) : M Hyp := do
  let mut spaces : Array FVarId := #[]
  let mut probs : Std.HashSet FVarId := {}
  let mut finite : Std.HashSet FVarId := {}
  let mut classes : Std.HashMap FVarId (Array Name) := {}
  -- 1 周目：型変数と型クラス仮定を集める
  for x in xs do
    let d ← x.fvarId!.getDecl
    let t ← whnfR d.type
    if t.isSort then spaces := spaces.push x.fvarId!; continue
    if t.isForall then continue
    if let some c ← isClass? t then
      -- 測度の仮定は最後の引数（測度），空間の仮定は最初の変数の引数（空間）について
      if c == ``MeasureTheory.IsProbabilityMeasure || c == ``MeasureTheory.IsFiniteMeasure then
        match t.getAppArgs.back? with
        | some (.fvar a) =>
          if c == ``MeasureTheory.IsProbabilityMeasure then probs := probs.insert a
          else finite := finite.insert a
        | _ => fail s!"型クラス {← ppExpr t}"
      else
        -- 実内積空間は係数体が ℝ であることを確かめる
        let c ← if c == ``InnerProductSpace then
            if (← whnfR t.getAppArgs[0]!).isConstOf ``Real then pure `RealInner
            else fail "実でない内積空間"
          else pure c
        match t.getAppArgs.find? (·.isFVar) with
        | some (.fvar a) => classes := classes.insert a ((classes.getD a #[]).push c)
        | _ => fail s!"型クラス {← ppExpr t}"
  let mut h : Hyp := {}
  for a in spaces do
    let kind ← spaceKind (classes.getD a #[])
    let subj ← if kind == "可測空間" && !(← isTopological (.fvar a)) then
        pure s!"({← space (.fvar a)},{← sigma (.fvar a)})"
      else space (.fvar a)
    h := h.add (.wo #[subj] kind)
  -- 仮定 `x ∈ S`，`a ≤ x`，`x ⊂ S` などで述べられる変数は，型だけの宣言を省く
  let mut described : Std.HashSet FVarId := {}
  -- 関数・線形写像の性質（可測・可積分・非負・有界）は宣言の述べ方に吸収する
  let mut used : Std.HashSet FVarId := {}
  let mut adj : Std.HashMap FVarId (Array String) := {}
  for x in xs do
    let t ← whnfR (← x.fvarId!.getDecl).type
    if !(← isProp t) then continue
    if let some ν := definingHyp? t then described := described.insert ν
    if let some v := probFamily? t then described := described.insert v
    if let some (.fvar f) := nonnegFn? t then
      adj := adj.insert f ((adj.getD f #[]).push "非負"); used := used.insert x.fvarId!
    -- `∀ n, Measurable (f n)`：可測関数の列
    if let .forallE _ _ b _ := t then
      if let (``Measurable, #[_, _, _, _, .app (.fvar f) (.bvar 0)]) := b.getAppFnArgs then
        adj := adj.insert f ((adj.getD f #[]).push "可測"); used := used.insert x.fvarId!
    match t.getAppFnArgs with
    | (``Membership.mem, #[_, _, _, _, .fvar a]) => described := described.insert a
    | (``LE.le, #[α, _, l, r]) =>
      -- `1 ≤ p` は p を，集合の包含 `A ⊆ S` は A を述べる
      if (← whnfR α).isAppOf ``Set then
        if let .fvar a := l then
          if !r.isFVar then described := described.insert a
      else if let .fvar a := r then described := described.insert a
    | (``HasSubset.Subset, #[_, _, .fvar a, _]) => described := described.insert a
    | (``LT.lt, #[_, _, _, .fvar a]) => described := described.insert a
    | (``MeasurableSet, #[_, _, .fvar a]) => described := described.insert a
    | (``Measurable, #[_, _, _, _, .fvar f]) =>
      adj := adj.insert f ((adj.getD f #[]).push "可測"); used := used.insert x.fvarId!
    | (``MeasureTheory.Integrable, args) =>
      if let .fvar f := args[args.size - 2]! then
        adj := adj.insert f (#[s!"${← math args.back!}$-可積分な"] ++ adj.getD f #[]); used := used.insert x.fvarId!
    | (`Wasserstein.IsBoundedFunctional, args) =>
      if let .fvar f := args.back! then
        adj := adj.insert f ((adj.getD f #[]).push "有界"); used := used.insert x.fvarId!
    | _ => pure ()
  -- 2 周目：データと仮定
  for x in xs do
    let d ← x.fvarId!.getDecl
    let t ← whnfR d.type
    if t.isSort then continue
    if !t.isForall && (← isClass? t).isSome then continue
    if used.contains x.fvarId! then continue
    if described.contains x.fvarId! && !probs.contains x.fvarId! then continue
    if ← isProp t then
      if let some ν := definingHyp? t then h := h.add (.raw (← definingDesc ν t))
      else if let some v := probFamily? t then h := h.add (.raw (← probFamilyDesc (.fvar v)))
      else if let (``Membership.mem, #[_, _, _, S, .fvar a]) := t.getAppFnArgs then
        h := h.add (.mem #[texName (← a.getDecl).userName] (← math S))
      else if let (``MeasurableSet, #[α, inst, .fvar a]) := t.getAppFnArgs then
        h := h.add (.mem #[texName (← a.getDecl).userName] (← sigmaOf α inst))
      else if displayHyp? t then h := { h with displays := h.displays.push (← displayDesc t) }
      else
        -- 積分を含む式の条件は別行立てにまとめる
        let m ← if t.isForall then pure none else try pure (some (← math t)) catch _ => pure none
        match m with
        | some m => if hasInt m then h := { h with displays := h.displays.push m }
                    else h := { h with parts := h.parts.push (.raw s!"${m}$", some false) }
        | none => h := { h with parts := h.parts.push (.raw (← prop t), some t.isForall) }
    else
      let n := texName d.userName
      let as := adj.getD x.fvarId! #[]
      match t.getAppFnArgs with
      | (``MeasureTheory.Measure, #[α, _]) =>
        if probs.contains x.fvarId! then
          h := h.add (.mem #[n] s!"\\Prob({← space α})")
        else
          let fin := if finite.contains x.fvarId! then "有限測度" else "測度"
          h := h.add (.wo #[n] s!"${← space α}$ 上の{fin}")
      | (``Real, #[]) => h := h.add (.mem #[n] "\\R")
      | (``Set, #[α]) =>
        match (← whnfR α).getAppFnArgs with
        | (``MeasureTheory.Measure, #[β, _]) => h := h.add (.wo #[n] s!"${← space β}$ 上の測度の集合")
        | (``Set, #[β]) => h := h.add (.wo #[n] s!"${← space β}$ の部分集合族")
        | _ => h := h.add (.raw (← binderDesc x))
      | (``LinearMap, args) =>
        let kind := if as.contains "有界" then "有界線形汎関数" else "線形写像"
        h := h.add (.wo #[s!"{n}\\colon {← space args[5]!}\\to {← space args[6]!}"] kind)
      | _ =>
        if t.isFVar then h := h.add (.mem #[n] (← space t))
        else if t.isForall && (← whnfR t.bindingDomain!).isConstOf ``Nat then
          -- 列：測度の列，関数の列
          let b ← whnfR t.bindingBody!
          match b.getAppFnArgs with
          | (``MeasureTheory.Measure, #[α, _]) =>
            h := h.add (.wo #[s!"({n}_k)_\{k\\in\\N}"] s!"${← space α}$ 上の測度の列")
          | _ =>
            let .forallE _ a c _ := b | fail s!"列の型 {← ppExpr t}"
            let noun := if as.contains "可測" then "可測関数" else "関数"
            h := h.add (.wo #[s!"({n}_n)_\{n\\in\\N}"] s!"${← space a}$ から ${← space c}$ への{noun}の列")
        else if t.isForall && !(← whnfR (t.bindingBody!)).isAppOf ``MeasureTheory.Measure then
          -- 関数 `f : X → ℝ`：「$f\colon X\to\R$ を μ-可積分な非負可測関数」
          let .forallE _ a b _ := t | unreachable!
          let pre := String.join (as.filter (· != "可測")).toList
          let noun := if as.contains "可測" then "可測関数" else "関数"
          h := h.add (.wo #[s!"{n}\\colon {← space a}\\to {← space b}"] (pre ++ noun))
        else h := h.add (.raw (← binderDesc x))
  return h

def endsAscii (s : String) : Bool := s.back == '$' || (s.back.toNat < 128 && s.back.isAlpha)

def toSuru (hyp : String) : String :=
  if endsAscii hyp then " とする" else "とする"

/-- 仮定の文。∀ を含む条件があれば (a)，(b)，… と列挙し，別行立ての条件は「が成り立つとする」で受ける。 -/
def hypText (h : Hyp) : String :=
  let enum := h.parts.any (·.2 == some true)
  let conds := h.parts.filterMap fun (p, c) => match p, c with
    | .raw s, some _ => some s
    | _, _ => none
  let decls := renderParts (if enum then h.parts.filterMap (fun (p, c) => if c.isNone then some p else none)
    else h.parts.map (·.1))
  let shi := if endsAscii decls then " とし，" else "とし，"
  if enum then
    let items := conds ++ h.displays.map (s!"\n\\[\n  {·}\n\\]\nが成り立つ")
    s!"{decls}{shi}次をみたすとする．\n{enumerate items letters}\n"
  else if h.displays.isEmpty then s!"{decls}{toSuru decls}．"
  else
    let disp := ",\\qquad\n  ".intercalate h.displays.toList
    s!"{decls}{shi}\n\\[\n  {disp}\n\\]\nが成り立つとする．"

/-- 文末。述語（「は tight」「は Borel 可測」）で終わるなら「である」を補う。 -/
def finish (c : String) : String :=
  if c.endsWith "\\end{enumerate}" then ""
  else if c.endsWith "成り立つ" || c.back == '$' then "．"
  else if endsAscii c then " である．"
  else "である．"

/-- 定理の主張を tex にする：仮定の文と「このとき」以下の結論。 -/
def theoremTex (ty : Expr) : M String := do
  forallTelescope ty fun xs concl => do
    let hyp := hypText (← binderParts xs)
    let c ← prop concl (top := true)
    let stop := finish c
    let sep := if c.startsWith "\\begin" then "\n" else ""
    return s!"{hyp}このとき，{sep}{c}{stop}"

/-- 定義を tex にする。内包表記なら `\{π ∈ 𝒫(T) \mid …\}` または条件の列挙，
命題なら「… であるとは，… が成り立つことをいう」，それ以外は `head := 本体`。 -/
def defTex (name : Name) (val : Expr) : M String := do
  lambdaTelescope val fun xs body => do
    let intro := hypText (← binderParts xs)
    let app := mkAppN (← mkConstWithLevelParams name) xs
    let head ← if (predicate? app).isSome then pure "" else math app
    match body.getAppFnArgs with
    | (``Set.ofPred, #[ty, p]) =>
      let n := match p with | .lam n _ _ _ => n | _ => `π
      withLocalDeclD n ty fun π => do
        let cs := conjuncts (mkApp p π).headBeta
        -- 先頭の `IsProbabilityMeasure π` は `π ∈ 𝒫(T)` と書く
        let (elem, rest) ← match cs[0]!.getAppFnArgs with
          | (``MeasureTheory.IsProbabilityMeasure, #[α, _, .fvar a]) =>
            if a == π.fvarId! then pure (s!"{← math π}\\in\\Prob({← space α})", cs.extract 1 cs.size)
            else pure (s!"{← math π}\\in {← space ty}", cs)
          | _ =>
            -- 関数の集合なら「$f\colon X\to\R$」
            match (← whnfR ty) with
            | .forallE _ a b _ => pure (s!"{← math π}\\colon {← space a}\\to {← space b}", cs)
            | _ => pure (s!"{← math π}", cs)
        -- 条件がすべて数式で書けるなら内包表記で，そうでなければ列挙で
        let ms ← rest.mapM fun c => do
          if c.isForall then return none
          try return some (← math c) catch _ => return none
        if ms.all (·.isSome) then
          let conds := ",\\ ".intercalate (ms.toList.map (·.get!))
          return s!"{intro}\n\\[\n  {head}:=\\left\\\{{elem}\\;\\middle|\\;{conds}\\right\\}\n\\]\nと定める．"
        return s!"{intro}${head}$ を，次をみたす ${elem}$ の全体と定める．\n{enumerate (← rest.mapM (prop ·))}"
    | _ =>
      if ← isProp body then
        let c ← prop body
        let tail := if c.back == '$' then " が成り立つことをいう．" else "ことをいう．"
        -- 述語の定義は「ℱ が tight であるとは」
        let subj ← match predicate? (mkAppN (← mkConstWithLevelParams name) xs) with
          -- 定義される語は太字にする
          | some (w, x) => pure s!"${← math x}$ が{spaced s!"\\textbf\{{w}}"}"
          | none => pure s!"${head}$ "
        if c.startsWith "\\begin{enumerate}" then return s!"{intro}{subj}であるとは，次が成り立つことをいう．\n{c}"
        return s!"{intro}{subj}であるとは，{c}{tail}"
      return s!"{intro}\n\\[\n  {head}:={← math body}\n\\]\nと定める．"

/-- 宣言の tex。 -/
def declTex (name : Name) : MetaM String := do
  let ci ← getConstInfo name
  match ci with
  | .defnInfo v => (defTex name v.value).run' {}
  | _ => (theoremTex ci.type).run' {}

/-- `#texgen name₁ name₂ …` で，各宣言の tex を JSON 行（`{"name", "tex"}`）で標準出力に出す。
失敗した宣言は `{"name", "error"}` を出す。 -/
elab "#texgen " ids:ident+ : command => do
  for id in ids do
    let name ← liftCoreM <| realizeGlobalConstNoOverloadWithInfo id
    let out ← liftTermElabM do
      try return Json.mkObj [("name", Json.str name.toString), ("tex", Json.str (← declTex name))]
      catch e => return Json.mkObj [("name", Json.str name.toString), ("error", Json.str (← e.toMessageData.toString))]
    IO.println out.compress

end TexGen
