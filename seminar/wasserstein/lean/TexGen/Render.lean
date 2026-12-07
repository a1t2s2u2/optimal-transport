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
  if s.length == 2 && s.endsWith "s" && s.front.isLower then pre else
  let base := (s.takeWhile (fun c => c != '\'')).toString
  let primes := (s.drop base.length).toString
  let greek : List (String × String) := [
    ("μ", "\\mu"), ("ν", "\\nu"), ("π", "\\pi"), ("σ", "\\sigma"), ("ξ", "\\xi"), ("η", "\\eta"),
    ("ρ", "\\rho"), ("γ", "\\gamma"), ("ε", "\\varepsilon"), ("δ", "\\delta"), ("φ", "\\varphi"), ("ω", "\\omega"), ("ψ", "\\psi"),
    ("lam", "\\lambda"), ("x₀", "x_0"),
    ("𝒞", "\\mathcal{C}"), ("𝒟", "\\mathcal{D}"), ("ℱ", "\\mathcal{F}"), ("ℰ", "\\mathcal{E}"),
    ("ℛ", "\\mathcal{R}"), ("𝒮", "\\mathcal{S}"), ("𝒰", "\\mathcal{U}"),
    ("sig", "\\sigma"), ("ip", "(\\cdot,\\cdot)")]
  -- 末尾の添字の数字が 2 桁以上なら `T₁₃` → `T_{13}`
  let subs := "₀₁₂₃₄₅₆₇₈₉".toList
  let tail := base.toList.reverse.takeWhile (subs.contains ·) |>.reverse
  if tail.length ≥ 2 then
    let digits := String.ofList (tail.map fun c => Char.ofNat ('0'.toNat + subs.idxOf c))
    s!"{dropR base tail.length}_\{{digits}}{primes}" else
  let base := match greek.lookup base with
    | some t => t
    | none => base.replace "₀" "_0" |>.replace "₁" "_1" |>.replace "₂" "_2"
  base ++ primes

/-- 型変数の名前（`X` → `\mathcal{X}`）。 -/
def spaceName (n : Name) : String :=
  let s := n.eraseMacroScopes.toString
  if s.length == 1 && s.all Char.isUpper && s != "K" && s != "I" then s!"\\mathcal\{{s}}" else s

structure St where
  /-- 直前に列挙した存在の条件（束縛変数について抽象化したもの）と，その位置（列挙の番号）。
  一意性の仮定が同じ条件なら「1 の条件 (a)，(b)」と参照する。 -/
  conds : Array Expr := #[]
  condsItem : Nat := 0
  /-- いま書いている最上位の列挙の番号 -/
  curItem : Nat := 0
  /-- 仮定 `m = generateFrom 𝒞` で σ-代数を読み替える空間（空間の型と `\sigma(\mathcal{C})`） -/
  sigmaOv : Array (Expr × String) := #[]
  /-- 包含写像 `Subtype.val : K → X` を `i` と書いたとき，その宣言（`i\colon K\to\mathcal{X}`） -/
  incl : Array String := #[]

abbrev M := StateRefT St MetaM

def fail {α} (msg : String) : M α := throwError m!"TexGen: {msg}"

def letters : Array String := #["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]

/-- 日本語の語句で数式を挟む。数式（`$`）に接する側にだけ空白を入れる。 -/
def wrap (pre mid post : String) : String :=
  let l := if mid.startsWith "$" then " " else ""
  let r := if mid.endsWith "$" then " " else ""
  s!"{pre}{l}{mid}{r}{post}"

def endsAscii (s : String) : Bool := s.back == '$' || (s.back.toNat < 128 && s.back.isAlpha)

/-- 「A，かつ B」：B が数式で始まるときは空白を入れる。 -/
def joinKatsu (its : List String) : String :=
  match its with
  | [] => ""
  | a :: rest => rest.foldl (fun acc b =>
      -- 「収束する，かつ」は「収束し，かつ」
      let acc := if acc.endsWith "する" then (acc.dropEnd 2).toString ++ "し" else acc
      acc ++ "，かつ" ++ (if b.startsWith "$" then " " else "") ++ b) a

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

/-- 部分集合を空間と見たときの記号（集合の変数名，`Lp ℝ 2 π` なら `L^2(\pi)`）。 -/
def subspaceName (s : Expr) : M String := do
  match s with
  | .fvar id => return texName (← id.getDecl).userName
  | _ =>
    match s.getAppFnArgs with
    | (``MeasureTheory.Lp, args) =>
      let p := args[args.size - 2]!
      let μ := args.back!
      let pS ← match p.getAppFnArgs with
        | (``OfNat.ofNat, #[_, n, _]) => pure (toString (n.rawNatLit?.getD 0))
        | _ => fail "Lp の指数が数でない"
      let .fvar μid := μ | fail "Lp の測度が変数でない"
      return s!"L^\{{pS}}({texName (← μid.getDecl).userName})"
    | _ => fail s!"部分集合として読めない {← ppExpr s}"

/-- 型を空間の記号にする（`X × Y` → `\mathcal{X}\times\mathcal{Y}`）。
位相をもたない可測空間は Radon–Nikodym の節の記号に合わせて `X` のまま書く。 -/
partial def space (ty : Expr) : M String := do
  let ty ← whnfR ty
  match ty with
  | .fvar id =>
    let n := (← id.getDecl).userName
    if ← isTopological ty then return spaceName n
    let s := n.eraseMacroScopes.toString
    -- ベクトル空間 `H` は Hilbert 空間の記号に合わせる
    if s == "H" then return "\\mathcal{H}"
    return s.replace "Ω" "\\Omega"
  | _ =>
    match ty.getAppFnArgs with
    | (``Prod, #[a, b]) => return s!"{← space a}\\times {← space b}"
    | (``Real, #[]) => return "\\R"
    | (``Nat, #[]) => return "\\N"
    | (``Rat, #[]) => return "\\mathbb{Q}"
    | (``ENNReal, #[]) => return "[0,\\infty]"
    | (``EReal, #[]) => return "[-\\infty,+\\infty]"
    -- 部分集合 `K` を空間と見たもの（`↥K`）
    | (``Subtype, #[_, .lam _ _ b _]) =>
      match b.getAppFnArgs with
      | (``Membership.mem, #[_, _, _, s, .bvar 0]) => subspaceName s
      | _ => fail s!"空間として読めない部分型 {← ppExpr ty}"
    | (``Set.Elem, #[_, s]) => subspaceName s
    | (``ContinuousMap, #[α, β, _, _]) =>
      unless (← whnfR β).isConstOf ``Real do fail "実数値でない連続関数の空間"
      return s!"C({← space α})"
    | _ => fail s!"空間として読めない型 {← ppExpr ty}"

/-- 型 `α` の可測集合の族（`𝓑(𝒳)` または `Σ`）。 -/
def sigma (α : Expr) : M String := do
  for (t, s) in (← get).sigmaOv do
    if t == α then return s
  if ← isTopological α then return s!"\\Borel({← space α})"
  -- 付録の抽象的な測度空間は `(Ω, 𝒜)`，Radon–Nikodym の節は `(X, Σ)`（北別府の記号）
  match ← space α with
  | "\\Omega" => return "\\mathcal{A}"
  | "\\Omega'" => return "\\mathcal{A}'"
  | "\\Omega''" => return "\\mathcal{A}''"
  | _ => return "\\Sigma"

/-- `MeasurableSet[m] A` の可測集合の族。`m = generateFrom 𝒞` なら `σ(𝒞)`。 -/
def sigmaOf (α inst : Expr) : M String := do
  if inst.isAppOf ``MeasurableSpace.generateFrom then
    match inst.appArg! with
    | .fvar id => return s!"\\sigma({texName (← id.getDecl).userName})"
    | _ => fail "生成する集合族が変数でない"
  -- 仮定 `m = generateFrom 𝒞` があれば `σ(𝒞)`
  if inst.isFVar then
    for d in ← getLCtx do
      if let (``Eq, #[_, l, r]) := d.type.getAppFnArgs then
        if l == inst && r.isAppOf ``MeasurableSpace.generateFrom then
          if let .fvar id := r.appArg! then
            return s!"\\sigma({texName (← id.getDecl).userName})"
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
    -- `∀ m z, 0 ≤ c m z` は `c` を返す（引数がすべて束縛変数）
    let rec strip (e : Expr) : Expr := match e with
      | .forallE _ _ b _ => strip b
      | e => e
    match (strip b).getAppFnArgs with
    | (``LE.le, #[_, _, z, .app f (.bvar 0)]) =>
      if isZeroLit z && !f.hasLooseBVars then some f else
      let r := Expr.app f (.bvar 0)
      let f := r.getAppFn
      if isZeroLit z && !f.hasLooseBVars && r.getAppArgs.all (·.isBVar) && r.getAppNumArgs > 0 then some f else none
    | (``LE.le, #[_, _, z, r]) =>
      let f := r.getAppFn
      if isZeroLit z && !f.hasLooseBVars && r.getAppArgs.all (·.isBVar) && r.getAppNumArgs > 0 then some f else none
    | _ => none
  | _ => none

/-- 文脈の仮定 `∀ xs, (前提) → 0 ≤ r` の `r` を `t` に単一化できて，前提がどれも
`∀ y, 0 ≤ s y` の形で（再帰的に）非負と分かるなら真（`L(φ_{n,x})` の非負性など）。 -/
partial def nonnegByHyps (t : Expr) (depth : Nat := 2) : MetaM Bool := do
  if depth == 0 then return false
  -- `c - r` は仮定 `∀ xs, r ≤ c` があれば非負
  if let (``HSub.hSub, #[_, _, _, _, c, r]) := t.getAppFnArgs then
    for d in ← getLCtx do
      if d.isImplementationDetail then continue
      let ty ← instantiateMVars d.type
      let ok ← withNewMCtxDepth do
        let (ms, _, concl) ← forallMetaTelescopeReducing ty
        let (``LE.le, #[_, _, r', c']) := concl.getAppFnArgs | return false
        -- 前件のある仮定（`P → r ≤ c`）は前件を確かめられないので使わない
        for m in ms do
          if ← isProp (← inferType m) then return false
        return (← isDefEq r' r) && (← isDefEq c' c)
      if ok then return true
  for d in ← getLCtx do
    if d.isImplementationDetail then continue
    let ty ← instantiateMVars d.type
    unless ty.isForall do continue
    let ok ← withNewMCtxDepth do
      let (ms, _, concl) ← forallMetaTelescopeReducing ty
      let r ← match concl.getAppFnArgs with
        | (``LE.le, #[_, _, z, r]) | (``LT.lt, #[_, _, z, r]) => if isZeroLit z then pure (some r) else pure none
        | _ => pure none
      let some r := r | return false
      unless ← isDefEq r t do return false
      for m in ms do
        let mt ← instantiateMVars (← inferType m)
        if (← instantiateMVars m).isMVar && (← isProp mt) then
          let good ← forallTelescopeReducing mt fun _ c => do
            match c.getAppFnArgs with
            | (``LE.le, #[_, _, z, s]) => if isZeroLit z then nonnegByHyps s (depth - 1) else pure false
            | _ => pure false
          unless good do return false
      return true
    if ok then return true
  return false

/-- `t` が非負と分かるか：明らかに非負な形か，文脈に仮定 `0 ≤ t` または `∀ x, 0 ≤ f x`（`t = f a`）がある。 -/
partial def nonneg (t : Expr) : M Bool := do
  if obviouslyNonneg t then return true
  -- 非負なものの商・積・和（`ε / 2` など）
  match t.getAppFnArgs with
  | (``HDiv.hDiv, #[_, _, _, _, a, b]) | (``HMul.hMul, #[_, _, _, _, a, b])
  | (``HAdd.hAdd, #[_, _, _, _, a, b]) =>
    if (← nonneg a) && (← nonneg b) then return true
  | (``OfNat.ofNat, _) => return true
  | (``Nat.cast, _) => return true
  | _ => pure ()
  for d in ← getLCtx do
    if d.isImplementationDetail then continue
    let ty ← instantiateMVars d.type
    if let (``LE.le, #[_, _, z, r]) := ty.getAppFnArgs then
      if isZeroLit z && r == t then return true
    if let (``LT.lt, #[_, _, z, r]) := ty.getAppFnArgs then
      if isZeroLit z && r == t then return true
    if let some f := nonnegFn? ty then
      if t.isApp && (t.getAppFn == f || t.appFn! == f) then return true
    -- `c - f y` は仮定 `∀ x, f x ≤ c` があれば非負
    if let (``HSub.hSub, #[_, _, _, _, c, .app f _]) := t.getAppFnArgs then
      if let .forallE _ _ b _ := ty then
        if let (``LE.le, #[_, _, .app f' (.bvar 0), c']) := b.getAppFnArgs then
          if f' == f && c' == c then return true
  nonnegByHyps t

/-- `f` が有限測度か（`(μ A).toReal` を `μ(A)` と書いてよいか）。 -/
def finiteMeasure (μ : Expr) : MetaM Bool := do
  try return (← synthInstance? (← mkAppM ``MeasureTheory.IsFiniteMeasure #[μ])).isSome
  catch _ => return false

/-- 仮定を局所的に置いて続ける（列挙の後の条件を，前の条件のもとで読む）。 -/
partial def withHyps {α} (hs : List Expr) (k : M α) : M α :=
  match hs with
  | [] => k
  | h :: t => withLocalDeclD `h h fun _ => withHyps t k

/-- 関数型で定義域が ℕ か（列か）。 -/
def isSeqType (t : Expr) : MetaM Bool := do
  match ← whnfR t with
  | .forallE _ a _ _ => return (← whnfR a).isConstOf ``Nat
  | _ => return false

/-- `fun z : X × X => dist z.1 z.2`（距離関数 `d` そのもの）か。 -/
def isDistFn (e : Expr) : Bool :=
  match e with
  | .lam _ _ b _ =>
    match b.getAppFnArgs with
    | (``Dist.dist, #[_, _, a, c]) =>
      a.isAppOfArity ``Prod.fst 3 && a.appArg! == .bvar 0 &&
      c.isAppOfArity ``Prod.snd 3 && c.appArg! == .bvar 0
    | _ => false
  | _ => false

/-- 値 1 の定数関数（`fun _ => 1` または `1`）か。 -/
def isConstOne (f : Expr) : Bool :=
  let one (b : Expr) := match b.getAppFnArgs with
    | (``OfNat.ofNat, #[_, n, _]) => n.rawNatLit? == some 1
    | (``One.one, _) => true
    | _ => false
  match f with
  | .lam _ _ b _ => !b.hasLooseBVars && one b
  | f => one f

/-- 直積の変数 `z : X × Y`（`X × Y × Z`）が座標 `z.1`，`z.2`（`z.1`，`z.2.1`，`z.2.2`）だけを通して
使われるなら，座標の変数 `x,y`（`x,y,z`）に置き換えて `k` を呼ぶ。`k` には座標の変数の組 `(x,y)` の名前と本体を渡す。
使えなければ `none`。 -/
def withCoords {α} (ty body : Expr) (k : String → Array Expr → Expr → MetaM α) : MetaM (Option α) := do
  let (``Prod, #[a, bc]) := (← whnfR ty).getAppFnArgs | return none
  withLocalDeclD `w ty fun w => do
    let body := body.instantiate1 w
    match (← whnfR bc).getAppFnArgs with
    | (``Prod, #[b, c]) =>
      -- 三つ組 `(x,y,z)`
      let r ← withLocalDeclD `x a fun x => withLocalDeclD `y b fun y => withLocalDeclD `z c fun z => do
        let bd := body.replace fun t =>
          if t.isAppOfArity ``Prod.fst 3 && t.appArg! == w then some x
          else if t.isAppOfArity ``Prod.fst 3 && t.appArg!.isAppOfArity ``Prod.snd 3 && t.appArg!.appArg! == w then some y
          else if t.isAppOfArity ``Prod.snd 3 && t.appArg!.isAppOfArity ``Prod.snd 3 && t.appArg!.appArg! == w then some z
          else none
        if bd.containsFVar w.fvarId! then return none
        return some (← k "(x,y,z)" #[x, y, z] bd)
      if r.isSome then return r
    | _ => pure ()
    withLocalDeclD `x a fun x => withLocalDeclD `y bc fun y => do
      let bd := body.replace fun t =>
        if t.isAppOfArity ``Prod.fst 3 && t.appArg! == w then some x
        else if t.isAppOfArity ``Prod.snd 3 && t.appArg! == w then some y else none
      -- 残りは関数の最後の引数としてだけ現れるなら組 `(x,y)` に置き換える（`c m z` → `c_m(x,y)`）
      let pr ← mkAppM ``Prod.mk #[x, y]
      let onlyLastArg := !(bd.replace fun t =>
          if t.isApp && t.appArg! == w && t.getAppFn.isFVar && t.getAppNumArgs ≥ 2 then some (mkConst ``True)
          else none).containsFVar w.fvarId!
      let bd := if bd.containsFVar w.fvarId! && onlyLastArg then bd.replace fun t =>
          if t.isApp && t.appArg! == w && t.getAppFn.isFVar && t.getAppNumArgs ≥ 2 then some (t.appFn!.app pr)
          else none else bd
      if bd.containsFVar w.fvarId! then return none
      return some (← k "(x,y)" #[x, y] bd)

mutual

/-- 数式（数式モードの LaTeX）。 -/
partial def math (e : Expr) : M String := do
  let e := e.headBeta
  if let .fvar id := e then return texName (← id.getDecl).userName
  if let some n := e.rawNatLit? then return toString n
  -- 関数 `fun x => e` は `x ↦ e`。距離関数そのものは `d`
  if isDistFn e then return "d"
  if let .lam _ _ b _ := e then
    if let (``Inner.inner, args) := b.getAppFnArgs then
      let x := args[args.size - 2]!
      let y := args.back!
      if x.isAppOfArity ``Prod.fst 3 && x.appArg! == .bvar 0 && y.isAppOfArity ``Prod.snd 3 && y.appArg! == .bvar 0 then
        return "(\\cdot,\\cdot)"
  if let .lam n ty body _ := e then return ← lamTex n ty body
  -- 変数の関数適用：測度族 `λ y` は添字 `λ_y`
  if let .fvar fid := e.getAppFn then
    if e.getAppNumArgs == 1 then return ← measureName e
    -- 関数列の値 `f n x` は `f_n(x)`
    if e.getAppNumArgs == 2 then
      let t ← whnfR (← fid.getType)
      -- 値が関数型でない（`C(K,ℝ)` など束ねた関数）なら二重添字 `ψ_{n,x}`
      if (← isSeqType t) && ((← whnfR (← inferType e)).isAppOf ``ContinuousMap ||
          (← whnfR (← inferType e)).isAppOf ``Set || (← whnfR (← inferType e)).isForall) then
        let args := e.getAppArgs
        return s!"{texName (← fid.getDecl).userName}_\{{← math args[0]!},{← math args[1]!}}"
      -- 測度の列の族 `lamn n y` は `λ^{(n)}_y`
      if (← fid.getDecl).userName.eraseMacroScopes == `lamn then
        let args := e.getAppArgs
        return s!"\\lambda^\{({← math args[0]!})}_\{{← math args[1]!}}"
      if ← isSeqType t then
        let args := e.getAppArgs
        -- 点が組 `(x,y)` なら括弧を重ねない
        let pt ← match args[1]!.getAppFnArgs with
          | (``Prod.mk, #[_, _, a, b]) => pure s!"({← math a},{← math b})"
          | _ => pure s!"({← math args[1]!})"
        return s!"{texName (← fid.getDecl).userName}_\{{← math args[0]!}}{pt}"
    -- 一般の二変数の関数族 `l f y` は `l_f(y)`
    if e.getAppNumArgs == 2 then
      let args := e.getAppArgs
      -- 正部分の密度 `lpos f y` は `l_{f^+}(y)`，`lpos (-f) y` は `l_{f^-}(y)`
      -- 正部分の密度 `lpos g y` は `l_g(y)`（`g` は `f⁺`，`f⁻` として現れる）
      if (← fid.getDecl).userName.eraseMacroScopes == `lpos then
        return s!"l_\{{← math args[0]!}}({← math args[1]!})"
      return s!"{texName (← fid.getDecl).userName}_\{{← math args[0]!}}({← math args[1]!})"
    -- 三変数 `ψ n c x` は `ψ_{n,c}(x)`
    if e.getAppNumArgs == 3 then
      let args := e.getAppArgs
      return s!"{texName (← fid.getDecl).userName}_\{{← math args[0]!},{← math args[1]!}}({← math args[2]!})"
    fail s!"変数の多変数適用 {← ppExpr e}"
  match e.getAppFnArgs with
  | (``OfNat.ofNat, #[_, n, _]) => math n
  | (``Top.top, #[α, _]) =>
    if (← whnfR α).isConstOf ``EReal then return "+\\infty"
    return "\\infty"
  | (``Bot.bot, #[α, _]) =>
    if (← whnfR α).isConstOf ``EReal then return "-\\infty"
    fail "EReal 以外の ⊥"
  | (``EmptyCollection.emptyCollection, _) => return "\\emptyset"
  | (``Real.toEReal, #[a]) => math a
  | (``GE.ge, #[_, _, a, b]) => return s!"{← math a}\\geq {← math b}"
  | (``GT.gt, #[_, _, a, b]) => return s!"{← math a}>{← math b}"
  | (``Set.Ici, #[_, _, a]) => return s!"[{← math a},\\infty)"
  | (``Compl.compl, #[ty, _, F]) =>
    let α ← match (← whnfR ty).getAppFnArgs with
      | (``Set, #[α]) => pure α
      | _ => fail "集合でない補集合"
    let sp ← space α
    let sp := if (← whnfR α).isAppOf ``Prod then s!"({sp})" else sp
    return s!"{sp}\\setminus {← math F}"
  | (`Wasserstein.supTex, #[A]) => return s!"\\sup {← math A}"
  | (`Wasserstein.infTex, #[A]) => return s!"\\inf {← math A}"
  | (`Wasserstein.limsupTex, #[a]) => return s!"\\limsup_\{k\\to\\infty}{← math a}_\{k}"
  | (`Wasserstein.liminfTex, #[a]) => return s!"\\liminf_\{k\\to\\infty}{← math a}_\{k}"
  | (`Wasserstein.ballTex, #[_, _, x, r]) => return s!"B_\{{← math r}}({← math x})"
  | (``Finset.sum, #[_, _, _, S, .lam n ty body _]) =>
    withLocalDeclD n ty fun i => do
      let (``Finset.range, #[m]) := S.getAppFnArgs |
        return s!"\\sum_\{{texName n}\\in {← math S}}{← atom (body.instantiate1 i) 2}"
      return s!"\\sum_\{{texName n}=0}^\{{← math m}-1}{← atom (body.instantiate1 i) 2}"
  | (``MeasureTheory.eLpNorm, args) =>
    let n := args.size
    return s!"\\norm\{{← math args[n-3]!}}_\{L^\{{← math args[n-2]!}}({← math args[n-1]!})}"
  | (``MeasureTheory.MemLp, args) =>
    let n := args.size
    return s!"{← math args[n-3]!}\\in L^\{{← math args[n-2]!}}({← math args[n-1]!})"
  | (``InfSet.sInf, #[_, _, S]) =>
    -- `sInf (f '' C)` は `\\inf_{u ∈ C} f(u)`
    let (``Set.image, #[α, _, f, C]) := S.getAppFnArgs | return s!"\\inf {← math S}"
    withLocalDeclD `u α fun u => do
      return s!"\\inf_\{{← math u}\\in {← math C}}{← math (f.beta #[u]).headBeta}"
  | (``Set.sInter, #[α, S]) =>
    withLocalDeclD `B α fun B => do return s!"\\bigcap_\{{← math B}\\in {← math S}}{← math B}"
  | (``Set.sUnion, #[α, S]) =>
    withLocalDeclD `B α fun B => do return s!"\\bigcup_\{{← math B}\\in {← math S}}{← math B}"
  | (``Set.univ, #[α]) => space α
  | (``Metric.ball, #[_, _, x, r]) => return s!"B_\{{← math r}}({← math x})"
  | (``Metric.closedBall, #[α, _, x, r]) =>
    return s!"\\\{y\\in {← space α}\\mid d(y,{← math x})\\leq {← math r}\\}"
  | (``Finset.range, #[m]) => return s!"\\\{0,\\dots,{← math m}-1\\}"
  | (``Set.iInter, #[_, _, f]) => bigOp "\\bigcap" e f
  | (``Disjoint, #[_, _, _, a, b]) => return s!"{← math a}\\cap {← math b}=\\emptyset"
  | (``Ne, #[_, a, b]) => return s!"{← math a}\\neq {← math b}"
  | (``Set.range, #[_, ι, f]) =>
    if let .lam n _ body _ := f then
      return ← withLocalDeclD n ι fun x => do
        return s!"\\\{{← math (body.instantiate1 x)}\\mid {texName n}\\in {← space ι}\\}"
    unless ← isSeqType (← inferType f) do fail "列でない値域"
    withLocalDeclD `n (mkConst ``Nat) fun n => do
      return s!"\\\{{← math (mkApp f n)}\\mid n\\in \\N\\}"
  | (``abs, #[_, _, _, a]) => return s!"\\abs\{{← math a}}"
  | (``Nat.cast, #[_, _, k]) => math k
  | (``MeasureTheory.Measure.real, #[_, _, μ, A]) => return s!"{← math μ}({← math A})"
  | (``ite, #[_, c, _, a, b]) =>
    -- 場合分け：条件 `0 ≤ t ∧ t ≤ 1` は `0\leq t\leq 1` とつなぐ
    let cond ← match c.getAppFnArgs with
      | (``And, #[p, q]) =>
        match p.getAppFnArgs, q.getAppFnArgs with
        | (``LE.le, #[_, _, x, y]), (``LE.le, #[_, _, y', z]) =>
          if y == y' then pure s!"{← math x}\\leq {← math y}\\leq {← math z}"
          else pure s!"{← math p},\\ {← math q}"
        | _, _ => pure s!"{← math p},\\ {← math q}"
      | _ => math c
    return s!"\\begin\{cases}{← math a},&{cond},\\\\{← math b},&\\text\{それ以外}\\end\{cases}"
  | (``Inv.inv, #[_, _, a]) =>
    let a := if a.isAppOfArity ``Nat.cast 3 then a.appArg! else a
    return s!"1/{← atom a 2}"
  | (``Inter.inter, #[_, _, a, b]) => return s!"{← math a}\\cap {← math b}"
  -- 正部分・負部分 `f⁺`，`f⁻`
  | (``PosPart.posPart, #[_, _, f]) => return s!"{← atom f 5}^\{+}"
  | (``NegPart.negPart, #[_, _, f]) => return s!"{← atom f 5}^\{-}"
  | (``Max.max, #[α, _, a, b]) =>
    if (← whnfR α).isAppOf ``Set then return s!"{← setAtom a}\\cup {← setAtom b}"
    -- 連続関数の正部分・負部分 `max (f x) 0 = f^+(x)`，`max (-f x) 0 = f^-(x)`
    if b.isAppOfArity ``OfNat.ofNat 3 && (b.getArg! 1).rawNatLit? == some 0 then
      let posNeg? : Option (Expr × Expr × String) := match a.getAppFnArgs with
        | (``DFunLike.coe, #[_, _, _, _, f, x]) => match f.getAppFnArgs with
          | (``Neg.neg, #[_, _, g]) => some (g, x, "-")
          | _ => some (f, x, "+")
        | (``Neg.neg, #[_, _, c]) => match c.getAppFnArgs with
          | (``DFunLike.coe, #[_, _, _, _, f, x]) => some (f, x, "-")
          | _ => none
        | _ => none
      if let some (f, x, sgn) := posNeg? then
        if (← whnfR (← inferType f)).isAppOf ``ContinuousMap then
          return s!"{← atom f 2}^\{{sgn}}({← math x})"
    return s!"\\max\\\{{← math a},{← math b}\\}"
  | (``HSub.hSub, #[_, _, _, _, a, b]) => return s!"{← math a}-{← atom b 2}"
  | (``Neg.neg, #[_, _, a]) => return s!"-{← atom a 2}"
  | (``Rat.cast, #[_, _, q]) => math q
  | (``HSMul.hSMul, #[_, _, _, _, a, f]) => return s!"{← atom a 3}\\,{← atom f 3}"
  -- 指示関数 `𝟏_A(x)`
  | (``Set.indicator, #[_, _, _, A, f, x]) =>
    -- 定数 `c` の指示関数 `c 𝟏_A(x)`
    if let .lam _ _ c _ := f then
      if !c.hasLooseBVars && !isConstOne f then
        return s!"{← atom c 2}\\,\\mathbf\{1}_\{{← math A}}({← math x})"
    -- 一般の関数 `f(x) 𝟏_A(x)`
    unless isConstOne f do
      return s!"{← atom (f.beta #[x]).headBeta 2}\\,\\mathbf\{1}_\{{← math A}}({← math x})"
    return s!"\\mathbf\{1}_\{{← math A}}({← math x})"
  | (`Wasserstein.indicatorOne, args) =>
    -- 引数が集合だけなら関数 `𝟏_A`，点まで与えれば値 `𝟏_A(x)`
    let last := args.back!
    if (← whnfR (← inferType last)).isAppOf ``Set then return s!"\\mathbf\{1}_\{{← math last}}"
    return s!"\\mathbf\{1}_\{{← math args[args.size - 2]!}}({← math last})"
  | (`Wasserstein.distToSet, #[_, _, x, A]) => return s!"d({← math x},{← math A})"
  | (`Wasserstein.distToSetOn, #[_, _, x, A, _]) => return s!"d({← math x},{← math A})"
  | (``MeasureTheory.Measure.dirac, #[_, _, x]) => return s!"\\delta_\{{← math x}}"
  -- 逆像・像。包含写像 `Subtype.val` は `i` と書き，その宣言を記録する
  | (``Set.preimage, #[_, _, f, B]) => return s!"{← fnName f}^\{-1}({← math B})"
  | (``Set.image, #[_, _, f, S]) => return s!"{← fnName f}({← math S})"
  | (``Subtype.val, #[_, _, a]) => math a
  | (``Function.comp, #[_, _, _, f, g]) => return s!"{← fnName f}\\circ {← fnName g}"
  | (``MeasureTheory.AEEqFun.cast, args) =>
    -- `↑↑g x`（`L²` の元の代表元の値）は `g(x)`
    if (← whnfR (← inferType args.back!)).isAppOf ``MeasureTheory.AEEqFun then math args.back!
    else return s!"{← fnName args[args.size - 2]!}({← math args.back!})"
  | (``Norm.norm, #[E, _, f]) =>
    if (← whnfR E).isAppOf ``ContinuousMap then return s!"\\norm\{{← math f}}_\\infty"
    if let some L := E.find? (·.isAppOf ``MeasureTheory.Lp) then
      return s!"\\norm\{{← math f}}_\{{← subspaceName L}}"
    return s!"\\norm\{{← math f}}"
  | (``MeasurableSet, #[α, inst, A]) => return s!"{← math A}\\in {← sigmaOf α inst}"
  | (``MeasureTheory.Lp, _) => subspaceName e
  -- 集合の `min`（`A ∩ B` を簡約したもの）は共通部分
  | (``Min.min, #[α, _, a, b]) =>
    unless (← whnfR α).isAppOf ``Set do return s!"\\min\\\{{← math a},{← math b}\\}"
    return s!"{← math a}\\cap {← math b}"
  | (``SDiff.sdiff, #[_, _, a, b]) => return s!"{← setAtom a}\\setminus {← setAtom b}"
  | (``Set.Nonempty, #[_, a]) => return s!"{← math a}\\neq\\emptyset"
  | (``Singleton.singleton, #[_, _, _, a]) => return s!"\\\{{← math a}\\}"
  | (``MeasureTheory.Measure.prod, #[_, _, _, _, μ, ν]) => return s!"{← math μ}\\otimes {← math ν}"
  -- 収束 `a_k → b (k → ∞)`
  | (``Filter.Tendsto, #[_, _, f, l, l']) =>
    unless l.isAppOf ``Filter.atTop do fail "atTop 以外の極限"
    unless l'.isAppOf ``nhds do fail "近傍フィルター以外への収束"
    let f ← if f.isLambda then pure f else do
      let .forallE _ dom _ _ ← whnfR (← inferType f) | fail "収束する列が関数でない"
      pure (Expr.lam `k dom (mkApp f (.bvar 0)) .default)
    let .lam n ty body _ := f | fail "収束する列が λ 式でない"
    withLocalDeclD n ty fun k => do
      return s!"{← math (body.instantiate1 k)}\\to {← math l'.appArg!}\\ ({texName n}\\to\\infty)"
  | (``Prod.mk, #[_, _, a, b]) => return s!"({← math a},{← math b})"
  | (``SProd.sprod, #[_, _, _, _, a, b]) =>
    -- 右結合の直積 `A × (B × C)` は `A × B × C` と書く
    let r ← if b.isAppOf ``SProd.sprod then math b else setAtom b
    return s!"{← setAtom a}\\times {r}"
  | (``HPow.hPow, #[_, _, _, _, a, b]) =>
    -- `2⁻¹ ^ N` は `2^{-N}`
    if let (``Inv.inv, #[_, _, c]) := a.getAppFnArgs then
      return s!"{← atom c}^\{-{← atom b 2}}"
    return s!"{← atom a}^\{{← math b}}"
  | (``HDiv.hDiv, #[_, _, _, _, a, b]) => return s!"{← atom a 2}/{← atom b 3}"
  | (``HMul.hMul, #[_, _, _, _, a, b]) => return s!"{← atom a 2}\\,{← atom b 2}"
  | (``HAdd.hAdd, #[_, _, _, _, a, b]) => return s!"{← math a}+{← math b}"
  | (``Eq, #[ty, a, b]) =>
    if (← whnfR ty).isAppOf ``MeasurableSpace then return s!"{← sigmaTex a}={← sigmaTex b}"
    return s!"{← math a}={← math b}"
  | (``Iff, #[a, b]) => return s!"{← math a}\\iff {← math b}"
  | (``LE.le, #[α, _, a, b]) =>
    -- 集合の `≤`（`⊆` を簡約したもの）は包含
    if (← whnfR α).isAppOf ``Set then return s!"{← math a}\\subset {← math b}"
    if (← whnfR α).isAppOf ``MeasurableSpace then return s!"{← sigmaTex a}\\subset {← sigmaTex b}"
    -- 単独の `0 ≤ b` は `b ≥ 0`（連鎖 `0 ≤ b ≤ 1` は chainRels が元の向きで組む）
    if isZeroLit a then return s!"{← math b}\\geq 0"
    return s!"{← math a}\\leq {← math b}"
  | (``LT.lt, #[_, _, a, b]) =>
    if isZeroLit a then return s!"{← math b}>0"
    return s!"{← math a}<{← math b}"
  | (``HasSubset.Subset, #[_, _, a, b]) => return s!"{← math a}\\subset {← math b}"
  | (``Membership.mem, #[_, _, _, s, a]) => return s!"{← math a}\\in {← math s}"
  | (``Not, #[p]) =>
    match p.getAppFnArgs with
    | (``Membership.mem, #[_, _, _, s, a]) => return s!"{← math a}\\notin {← math s}"
    | (``Eq, #[_, a, b]) => return s!"{← math a}\\neq {← math b}"
    | _ => fail s!"否定 {← ppExpr p}"
  | (``Dist.dist, #[_, _, a, b]) => return s!"d({← math a},{← math b})"
  | (``ENorm.eNorm, #[_, _, a]) => return s!"\\abs\{{← math a}}"
  | (``ENNReal.ofReal, #[t]) =>
    if ← nonneg t then return ← math t
    -- 正部分・負部分 `f^+(y) = max{f(y), 0}`，`f^-(y) = max{-f(y), 0}`
    if let .app (.fvar f) y := t then return s!"{texName (← f.getDecl).userName}^\{+}({← math y})"
    if let (``Neg.neg, #[_, _, .app (.fvar f) y]) := t.getAppFnArgs then
      return s!"{texName (← f.getDecl).userName}^\{-}({← math y})"
    else fail s!"非負と分からない ofReal {← ppExpr t}"
  | (``ENNReal.toReal, #[v]) =>
    match v.getAppFnArgs with
    | (``DFunLike.coe, #[_, _, _, _, μ, _]) =>
      if ← finiteMeasure μ then math v else fail s!"有限と分からない測度の値 {← ppExpr v}"
    -- 有限と分かる場合分けの中で使う `[0,∞]` 値関数の値（`s(y) < ∞` のとき）はそのまま書く
    | _ => if v.getAppFn.isFVar then math v else fail s!"toReal {← ppExpr v}"
  | (``Inner.inner, args) =>
    let a := args[args.size - 2]!
    -- `L²(π)` の内積は `(g,h)_π`
    let sub ← match (← inferType a).find? (·.isAppOf ``MeasureTheory.Lp) with
      | some L => match L.getAppArgs.back! with
        | .fvar id => pure s!"_\{{texName (← id.getDecl).userName}}"
        | _ => pure ""
      | none => pure ""
    return s!"({← math a},{← math args.back!}){sub}"
  | (`Wasserstein.AbsCont, #[_, _, ν, μ]) => return s!"{← math ν}\\ll {← math μ}"
  | (`Wasserstein.Cb, #[α, _]) => return s!"C_b({← space α})"
  | (`Wasserstein.WeakConvOn, #[a, b, c, d, η, _, η', _]) =>
    -- 確率測度であることは引数（インスタンス）で表す
    math (mkAppN (.const `Wasserstein.WeakConv e.getAppFn.constLevels!) #[a, b, c, d, η, η'])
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
  | (`Wasserstein.PpOn, #[α, _, _, _, p, _, x₀]) =>
    return s!"\\Pp\{{← math p}}({← space α};{← math x₀})"
  | (`Wasserstein.CouplingsOn, #[_, _, _, _, _, _, _, _, μ, _, ν, _]) =>
    return s!"\\Couplings({← math μ},{← math ν})"
  | (`Wasserstein.Pp, #[α, _, _, _, p, x₀]) =>
    -- 基点 x₀ を落とさず明示する
    return s!"\\Pp\{{← math p}}({← space α};{← math x₀})"
  | (`Wasserstein.moment, #[α, _, _, _, p, x₀, μ]) =>
    return s!"\\int_\{{← space α}}d(x,{← math x₀})^\{{← math p}}\\,\\d {← measureName μ}(x)"
  | (`Wasserstein.Wp, #[_, _, _, _, p, μ, ν]) => return s!"\\Wass_\{{← math p}}({← math μ},{← math ν})"
  | (`Wasserstein.WpOn, #[_, _, _, _, p, _, _, μ, ν, _, _]) => return s!"\\Wass_\{{← math p}}({← math μ},{← math ν})"
  | (`Wasserstein.W, #[_, _, _, _, p, μ, ν]) => return s!"\\Wass_\{{← math p}}({← math μ},{← math ν})"
  | (`Wasserstein.cost, #[α, _, _, _, p, π]) =>
    return s!"\\int_\{{← space α}\\times {← space α}}d(x,y)^\{{← math p}}\\,\\d {← measureName π}(x,y)"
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
  | (``MeasureTheory.Measure.sum, #[_, _, _, f]) => bigOp "\\sum" e f
  | (``tsum, #[_, _, _, _, f, _]) => bigOp "\\sum" e f
  | (``iInf, #[_, _, _, f]) => bigOp "\\inf" e f
  | (``iSup, #[_, _, _, f]) => bigOp "\\sup" e f
  -- 内包表記
  | (``Set.ofPred, #[ty, p]) => setBuilder ty p
  | (c, _) => fail s!"対応表にない定数 {c}（式 {← ppExpr e}）"

/-- 集合演算（直積・合併・差）の項は括弧で囲む。直積空間全体 `𝒳 × 𝒴` も同様。 -/
partial def setAtom (e : Expr) : M String := do
  let m ← math e
  let ops := [``SProd.sprod, ``SDiff.sdiff, ``Union.union, ``Max.max, ``Inter.inter, ``Min.min]
  if ops.any (e.isAppOf ·) then return s!"({m})"
  if e.isAppOf ``Set.univ && (m.splitOn "\\times").length > 1 then return s!"({m})"
  return m

/-- `fun x => b` を `x ↦ b` にする。直積の変数が座標 `z.1`，`z.2` だけを通して使われるなら `(x,y) ↦ b`。 -/
partial def lamTex (n : Name) (ty body : Expr) : M String := do
  -- `fun x => f x` は `f`
  let eta := (Expr.lam n ty body .default).eta
  if eta.isFVar || eta.isAppOf ``DFunLike.coe then return ← math eta
  let st ← get
  if let some (r, st') ← withCoords ty body (fun v _ bd => do (do return s!"{v}\\mapsto {← math bd}").run st) then
    set st'; return r
  withLocalDeclD n ty fun x => return s!"{texName n}\\mapsto {← math (body.instantiate1 x)}"

/-- 括弧が必要なら付ける。`lvl` は置く位置の強さ（2：積・差の右辺，3：分母・スカラー倍，4：冪の底・測度名）で，
式の演算子がそれより弱いときに括弧を付ける。 -/
partial def atom (e : Expr) (lvl : Nat := 4) : M String := do
  let s ← math e
  let e := e.headBeta
  -- 非負で `t` と書く `ENNReal.ofReal t` は `t` の結合の強さで括弧を決める
  let e ← if e.isAppOfArity ``ENNReal.ofReal 1 then
      (do if ← nonneg e.appArg! then pure e.appArg! else pure e) else pure e
  let prec : Nat :=
    if e.isLambda then 0 else
    match e.getAppFn.constName? with
    | some ``HAdd.hAdd | some ``HSub.hSub => 1
    | some ``HMul.hMul | some ``HDiv.hDiv | some ``HSMul.hSMul | some ``Neg.neg => 2
    | some ``HPow.hPow => 3
    | some ``tsum | some ``Finset.sum => 2
    | some ``MeasureTheory.Measure.map | some ``MeasureTheory.Measure.prod | some ``Function.comp => 0
    | _ => 5
  if hasInt s && (lvl ≥ 3 || prec < lvl) then return s!"\\biggl({s}\\biggr)"
  if prec < lvl then return s!"({s})"
  return s

/-- 測度（または測度族の値 `λ y`）の名前。 -/
partial def measureName (μ : Expr) : M String := do
  match μ.headBeta with
  | .fvar id => return texName (← id.getDecl).userName
  | .app (.fvar id) y =>
    -- 測度の族は添字（`λ_y`），関数は括弧（`f(x)`）
    let n := texName (← id.getDecl).userName
    let t ← whnfR (← id.getType)
    unless t.isForall do return s!"{n}({← math y})"
    let cod ← whnfR t.bindingBody!
    -- 自然数の列は添字（`m_n`）。ただし部分列の添字写像（文脈に `StrictMono φ` がある）は `φ(k)` と書く
    let isSubseq := cod.isConstOf ``Nat && ((← id.getDecl).userName.eraseMacroScopes == `φ ||
      (← getLCtx).any fun d => d.type.isAppOf ``StrictMono && d.type.appArg! == .fvar id)
    if (cod.isAppOf ``MeasureTheory.Measure || cod.isForall ||
        ((← whnfR t.bindingDomain!).isConstOf ``Nat && !isSubseq) || cod.isAppOf ``Set) then
      return s!"{n}_\{{← math y}}"
    if let (``Prod.mk, #[_, _, a, b]) := y.getAppFnArgs then
      if n == "(\\cdot,\\cdot)" then return s!"({← math a},{← math b})"
      return s!"{n}({← math a},{← math b})"
    return s!"{n}({← math y})"
  | μ => atom μ

/-- 写像の名前（座標射影など）。 -/
partial def fnName (f : Expr) : M String := do
  match f.getAppFnArgs with
  | (``Prod.fst, _) => return "\\mathrm{pr}_1"
  | (``Prod.snd, _) => return "\\mathrm{pr}_2"
  | (``Subtype.val, #[α, .lam _ _ b _]) =>
    match b.getAppFnArgs with
    | (``Membership.mem, #[_, _, _, K, .bvar 0]) =>
      let d := s!"i\\colon {← math K}\\to {← space α}"
      modify fun st => if st.incl.contains d then st else { st with incl := st.incl.push d }
      return "i"
    | _ => fail "部分型の包含写像"
  | _ => math f

/-- σ-代数（`MeasurableSpace` の項）：`generateFrom 𝒮` は `σ(𝒮)`，`borel` と Borel 空間の構造は `𝓑(𝒳)`，
直積の構造は `𝓑(𝒳) ⊗ 𝓑(𝒴)`。 -/
partial def sigmaTex (m : Expr) : M String := do
  let m ← whnfR m
  match m.getAppFnArgs with
  | (``MeasurableSpace.generateFrom, #[_, S]) => return s!"\\sigma({← math S})"
  | (``borel, #[α, _]) => return s!"\\Borel({← space α})"
  | (``Prod.instMeasurableSpace, #[_, _, m₁, m₂]) => return s!"{← sigmaTex m₁}\\otimes {← sigmaTex m₂}"
  | _ =>
    let ty ← whnfR (← inferType m)
    let .app _ α := ty | fail s!"σ-代数として読めない {← ppExpr m}"
    sigma α

partial def lintegral (μ f : Expr) : M String := do
  let (dom, ν) ← match μ.getAppFnArgs with
    | (``MeasureTheory.Measure.restrict, #[_, _, ν, B]) => pure (some B, ν)
    | _ => pure (none, μ)
  -- η 簡約された被積分関数 `⇑f` は `fun x => f x` に戻す
  let f ← if f.isLambda then pure f else do
    let .forallE _ dom _ _ ← whnfR (← inferType f) | fail "被積分関数が関数でない"
    pure (Expr.lam `x dom (mkApp f (.bvar 0)) .default)
  let .lam n ty body _ := f | fail "被積分関数が λ 式でない"
  -- 被積分関数が座標だけを通して変数を使うなら，`(x,y)`，`(x,y,z)` と書く
  let domS ← match dom with
    | some B => math B
    | none => space ty
  let st ← get
  if let some (r, st') ← withCoords ty body (fun v _ bd => do
      (do return s!"\\int_\{{domS}}{← atom bd 2}\\,\\d {← measureName ν}{v}").run st) then
    set st'; return r
  withLocalDeclD n ty fun y => do
    let b ← atom (body.instantiate1 y) 2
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
        else pure (subs.push (← try pure s!"{texName n}\\in {← space ty}" catch _ => pure (texName n)))
      if body.isAppOf name then
        let f' := body.getAppArgs.back!
        go f' subs
      else
        let b ← if op == "\\sum" then atom body 2 else math body
        return s!"{op}_\{{",".intercalate subs.toList}}{b}"
  go f #[]

/-- 内包表記 `{z | ∃ x, z = e x}` を `\{e(x) \mid x ∈ 𝒳\}` に，`{z | P z}` を `\{z ∈ T \mid P\}` にする。 -/
partial def setBuilder (ty p : Expr) : M String := do
  let .lam n _ body _ := p | fail "内包表記の中身が λ 式でない"
  -- 条件：述語は文字で書く
  let condTex (c : Expr) : M String := do
    match c.getAppFnArgs with
    | (``IsClosed, #[_, _, F]) => return s!"{← math F}\\text\{ は閉集合}"
    | (``Set.Finite, #[_, t]) => return s!"{← math t}\\text\{ は有限集合}"
    | (``Measurable, args) => return s!"{← math args.back!}\\text\{ は可測}"
    | _ => math c
  withLocalDeclD n ty fun z => do
    let body := body.instantiate1 z
    -- `{S | ∃ A B, P A ∧ Q B ∧ S = A ×ˢ B}` は `\{A × B \mid A ∈ …, B ∈ …\}`
    let multi := match body.getAppFnArgs with
      | (``Exists, #[_, .lam _ _ (.app (.app (.const ``Exists _) _) _) _]) => true
      | (``Exists, #[_, .lam _ _ b _]) => b.isAppOf ``And
      | _ => false
    if multi then
      let rec peel (e : Expr) (xs : Array Expr) (k : Array Expr → Expr → M String) : M String :=
        match e.getAppFnArgs with
        | (``Exists, #[α, .lam m _ q _]) => withLocalDeclD m α fun x => peel (q.instantiate1 x) (xs.push x) k
        | _ => k xs e
      return ← peel body #[] fun xs inner => do
        let cs := conjuncts inner
        let (``Eq, #[_, l, r]) := cs.back!.getAppFnArgs | fail "内包表記の最後が等式でない"
        unless l == z do fail "内包表記の等式の左辺が元でない"
        -- 数の型の束縛変数は `q ∈ ℚ` と書く
        let mut nums : Array String := #[]
        for x in xs do
          let t ← whnfR (← inferType x)
          if t.isConstOf ``Rat || t.isConstOf ``Nat || t.isConstOf ``Int || t.isConstOf ``Real then
            nums := nums.push s!"{← math x}\\in {← space t}"
        let conds := nums ++ (← (cs.extract 0 (cs.size - 1)).mapM condTex)
        return s!"\\\{{← math r}\\mid {",\\,".intercalate conds.toList}\\}"
    if let (``Exists, #[α, .lam m _ q _]) := body.getAppFnArgs then
      let ok ← withLocalDeclD m α fun x => do
        let q := q.instantiate1 x
        if let (``Eq, #[_, l, r]) := q.getAppFnArgs then
          if l == z then return some s!"\\\{{← math r}\\mid {texName m}\\in {← space α}\\}"
        return none
      if let some s := ok then return s
    -- 部分集合の族 `{A | …}` の元は `A ⊂ Ω` と書く
    let elem ← try pure s!"{texName n}\\in {← space ty}" catch _ => do
      let (``Set, #[α]) := (← whnfR ty).getAppFnArgs | fail "内包表記の元の型"
      pure s!"{texName n}\\subset {← space α}"
    let mut cs := conjuncts body
    let mut elem := elem
    -- 先頭の `MeasurableSet A` は元の述べ方に吸収する（`{A ∈ σ(𝒞) | …}`）
    if let (``MeasurableSet, #[α, inst, A]) := cs[0]!.getAppFnArgs then
      if A == z && cs.size > 1 then
        elem := s!"{texName n}\\in {← sigmaOf α inst}"
        cs := cs.extract 1 cs.size
    if let (``Membership.mem, #[_, _, _, S, A]) := cs[0]!.getAppFnArgs then
      if A == z && cs.size > 1 && !S.containsFVar z.fvarId! then
        elem := s!"{texName n}\\in {← math S}"
        cs := cs.extract 1 cs.size
    let conds ← cs.mapM condTex
    return s!"\\\{{elem}\\mid {",\\,".intercalate conds.toList}\\}"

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
  if ty.isSort then return s!"集合 ${spaceName (← x.fvarId!.getDecl).userName}$"
  match ty.getAppFnArgs with
  | (``Finset, #[α]) => return s!"有限集合 ${n}\\subset {← space α}$"
  | (``Set, #[α]) =>
    match (← whnfR α).getAppFnArgs with
    | (``MeasureTheory.Measure, #[β, _]) => return s!"${← space β}$ 上の測度の集合 ${n}$"
    | (``Set, #[β]) => return s!"${← space β}$ の部分集合族 ${n}$"
    | _ => return s!"集合 ${n}\\subset {← space α}$"
  | (``MeasureTheory.Measure, #[α, _]) => return s!"${n}$（${← space α}$ 上の測度）"
  | (``LinearMap, args) => return s!"線形写像 ${n}\\colon {← space args[5]!}\\to {← space args[6]!}$"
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
        return s!"${← space α}$ の部分集合の族 $({n}_i)_\{i\\in {← space a}}$"
      | _ =>
        if b.hasLooseBVars then fail s!"束縛変数の型 {← ppExpr ty}"
        if b.isProp then return s!"${← space a}$ 上の性質 ${n}$"
        if nat then
          if let .forallE _ c d _ := (← whnfR b) then
            return s!"${← space c}$ から ${← space d}$ への関数の列 $({n}_n)_\{n\\in\\N}$"
        if nat && !b.isForall && !(← whnfR b).isConstOf ``Nat then
          if (← whnfR b).isConstOf ``Real then return s!"実数列 $({n}_k)_\{k\\in\\N}$"
          return s!"${← space b}$ の点列 $({n}_n)_\{n\\in\\N}$"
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

/-- 述語として定義した性質の述べ方：主語，語の前（「$A$ の」），語（定義では太字にする），語の後（「する」），
定義のあとに導入する記号（「$f_n\downarrow f$ と書く」）。 -/
structure Pred where
  subj : Expr
  pre : String := ""
  term : String
  post : String := ""
  symb : Option String := none

/-- 主語の数式：型なら空間，列なら `(x_n)_{n ∈ ℕ}`（実数列は `(a_k)_{k ∈ ℕ}`）。 -/
def subjTex (x : Expr) : M String := do
  let t ← whnfR (← inferType x)
  if t.isSort then return ← space x
  if let .fvar id := x then
    if let .forallE _ a b _ := t then
      if (← whnfR a).isConstOf ``Nat then
        let k := if (← whnfR b).isConstOf ``Real then "k" else "n"
        return s!"({texName (← id.getDecl).userName}_{k})_\{{k}\\in\\N}"
  math x

/-- 述語として定義した性質（「`ℱ` は tight」「`M` は `A` の上界」）。 -/
def predM? (e : Expr) : M (Option Pred) := do
  let args := e.getAppArgs
  let simple (w : String) : M (Option Pred) := pure (some { subj := args.back!, term := w })
  let ofType (w : String) : M (Option Pred) := pure (some { subj := args[0]!, term := w })
  match e.getAppFn.constName? with
  | some `Wasserstein.IsTight => simple "tight"
  | some `Wasserstein.IsPiSystemTex => simple "$\\pi$-系"
  | some `Wasserstein.IsLambdaSystem => simple "$\\lambda$-系"
  | some `Wasserstein.IsBoundedFunctional => simple "有界"
  | some `Wasserstein.BddAboveTex => simple "上に有界"
  | some `Wasserstein.BddBelowTex => simple "下に有界"
  | some `Wasserstein.IsUpperBoundTex =>
    return some { subj := args[1]!, pre := s!"${← math args[0]!}$ の", term := "上界" }
  | some `Wasserstein.IsLowerBoundTex =>
    return some { subj := args[1]!, pre := s!"${← math args[0]!}$ の", term := "下界" }
  | some `Wasserstein.IsSupTex =>
    return some { subj := args[1]!, pre := s!"${← math args[0]!}$ の", term := "上限" }
  | some `Wasserstein.IsInfTex =>
    return some { subj := args[1]!, pre := s!"${← math args[0]!}$ の", term := "下限" }
  | some `Wasserstein.IsMetricTex =>
    let d := args.back!
    let .forallE _ dom _ _ ← whnfR (← inferType d) | return none
    let α := (← whnfR dom).getAppArgs[0]!
    return some { subj := d, pre := s!"${← space α}$ 上の", term := "距離" }
  | some `Wasserstein.IsInnerProductTex =>
    return some { subj := args.back!, pre := s!"${← space args[0]!}$ 上の", term := "内積" }
  | some `Wasserstein.IsOpenTex => simple "開集合"
  | some `Wasserstein.IsClosedTex => simple "閉集合"
  | some `Wasserstein.ContinuousTex => simple "連続"
  | some `Wasserstein.IsCompactTex => simple "compact"
  | some `Wasserstein.DenseTex => simple "稠密"
  | some `Wasserstein.SeparableTex => ofType "可分"
  | some `Wasserstein.CompleteTex => ofType "完備"
  | some `Wasserstein.PolishTex => ofType "Polish 空間"
  | some `Wasserstein.CauchySeqTex => simple "Cauchy 列"
  | some `Wasserstein.IsSimpleTex => simple "非負単関数"
  | some `Wasserstein.PointwiseTex =>
    return some { subj := args[1]!, pre := s!"${← math args[2]!}$ に", term := "各点収束", post := "する" }
  | some `Wasserstein.MonoDecTex =>
    return some { subj := args[1]!, pre := s!"${← math args[2]!}$ に", term := "単調減少に各点収束",
                  post := "する", symb := some s!"{← math args[1]!}_n\\downarrow {← math args[2]!}" }
  | some `Wasserstein.MonoIncTex =>
    return some { subj := args[1]!, pre := s!"${← math args[2]!}$ に", term := "単調増加に各点収束",
                  post := "する", symb := some s!"{← math args[1]!}_n\\uparrow {← math args[2]!}" }
  | some `Wasserstein.AETex =>
    return some { subj := args.back!, term := s!"${← math args[args.size - 2]!}$-a.e.", post := " に成り立つ" }
  | _ => return none

/-- 「`$x$` は 語」（`neg` なら否定）。 -/
def Pred.render (p : Pred) (neg := false) : M String := do
  let tail := if !neg then p.post
    else if p.post == "する" then "しない"
    else if p.post.endsWith "成り立つ" then (p.post.dropEnd 2).toString ++ "たない"
    else p.post ++ "でない"
  return s!"${← subjTex p.subj}$ は{spaced (p.pre ++ p.term)}{tail}"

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

/-- 関係（`≤`，`<`，`⊆`）の両辺。 -/
def relSides? (e : Expr) : Option (Expr × Expr) :=
  match e.getAppFnArgs with
  | (``LE.le, #[_, _, a, b]) => some (a, b)
  | (``LT.lt, #[_, _, a, b]) => some (a, b)
  | (``HasSubset.Subset, #[_, _, a, b]) => some (a, b)
  | (``Eq, #[_, a, b]) => some (a, b)
  | _ => none

/-- 関係の記号（連鎖では `0 < r` も `r > 0` と書き換えない）。 -/
def relOp (e : Expr) : M String := do
  match e.getAppFnArgs with
  | (``LE.le, #[α, _, _, _]) => if (← whnfR α).isAppOf ``Set then return "\\subset " else return "\\leq "
  | (``LT.lt, _) => return "<"
  | (``HasSubset.Subset, _) => return "\\subset "
  | (``Eq, _) => return "="
  | _ => fail "関係でない"

/-- 隣り合う関係で右辺と左辺が一致するものを連鎖 `a ≤ b ≤ c` にまとめる。
数式の配列（まとめたもの）を返す。 -/
def chainRels (cs : Array Expr) : M (Array (Option String)) := do
  let mut out : Array (Option String) := #[]
  -- 連鎖した数式の切れ目（左辺，各関係と右辺）。長い連鎖は別行立てで関係ごとに改行する
  let mut parts : Array (Array String) := #[]
  let mut prev : Option Expr := none
  -- 直前の数式が連鎖の始まりなら，その関係（`0 < r` を `r > 0` と書いたものを `0<r` に戻すため）
  let mut start : Option Expr := none
  for c in cs do
    match relSides? c, prev with
    | some (a, b), some r =>
      if a == r then
        -- 直前の数式に右側だけを継ぎ足す
        let tail := s!"{← relOp c}{← math b}"
        match out.back? with
        | some (some m) =>
          let (m, ps) ← match start with
            | some c0 => match relSides? c0 with
              | some (a0, b0) =>
                pure (s!"{← math a0}{← relOp c0}{← math b0}", #[← math a0, s!"{← relOp c0}{← math b0}"])
              | none => pure (m, parts.back!)
            | none => pure (m, parts.back!)
          out := out.pop.push (some (m ++ tail)); parts := parts.pop.push (ps.push tail)
          prev := some b; start := none; continue
        | _ => pure ()
      out := out.push (← try pure (some (← math c)) catch _ => pure none); parts := parts.push #[]
      prev := some b; start := some c
    | some (_, b), none =>
      out := out.push (← try pure (some (← math c)) catch _ => pure none); parts := parts.push #[]
      prev := some b; start := some c
    | none, _ => out := out.push none; parts := parts.push #[]; prev := none; start := none
  return (out.zip parts).map fun (m?, ps) => m?.map fun m =>
    if ps.size ≥ 3 && hasInt m && m.length > 160 then
      s!"\\begin\{aligned}{ps[0]!}&{"\\\\\n  &".intercalate (ps.extract 1 ps.size).toList}\\end\{aligned}"
    else m

/-- 「$x$ は W」を条件の形「$x$ が W」にする（「ならば」の前）。 -/
def toGa (h : String) : String :=
  if h.startsWith "$" then
    match (h.drop 1).toString.splitOn "$ は" with
    | first :: rest@(_ :: _) =>
      if first.contains '$' then h else s!"${first}$ が{"$ は".intercalate rest}"
    | _ => h
  else h

mutual

/-- 命題（日本語の文）。`top` のときは連言を列挙にする。 -/
partial def prop (e : Expr) (top := false) : M String := do
  let e := e.headBeta
  match e.getAppFnArgs with
  | (``And, _) =>
    -- 二つの関係が連鎖するなら `$a ≤ b ≤ c$`
    let cs := conjuncts e
    if cs.size ≥ 2 then
      let ch ← chainRels cs
      if ch.size == 1 then
        if let some (some m) := ch[0]? then
          if hasInt m then return s!"\n\\[\n  {m}\n\\]\nが成り立つ"
          return s!"${m}$"
    if top then
      let mut its := #[]
      for c in conjuncts e do
        modify fun st => { st with curItem := its.size + 1 }
        its := its.push (← prop c)
      return enumerate its
    let its ← (conjuncts e).mapM (prop ·)
    -- 入れ子の列挙は (a)，(b)，… で番号と区別する
    if its.size > 2 then return enumerate its letters
    else return joinKatsu its.toList
  | (``Exists, #[_, .lam n ty body _]) => existsProp false n ty body
  | (``ExistsUnique, #[_, .lam n ty body _]) => existsProp true n ty body
  | (``MeasureTheory.IsFiniteMeasure, #[_, _, μ]) => return s!"${← measureName μ}$ は有限測度"
  | (``MeasureTheory.IsProbabilityMeasure, #[_, _, μ]) =>
    let m ← if μ.isAppOf ``MeasureTheory.Measure.prod || μ.isAppOf ``MeasureTheory.Measure.map then math μ
      else measureName μ
    return s!"${m}$ は確率測度"
  | (``Continuous, args) => return s!"${← math args.back!}$ は連続"
  | (``Measurable, #[_, _, _, _, f]) =>
    if isDistFn f.headBeta then return "$d$ は Borel 可測"
    match f.headBeta with
    | .lam n ty body _ =>
      return s!"${← lamTex n ty body}$ は{← measWord ty}"
    | f =>
      let .forallE _ a _ _ ← whnfR (← inferType f) | fail "可測性の対象が関数でない"
      return s!"${← fnName f}$ は{← measWord a}"
  | (``MeasureTheory.Integrable, args) =>
    return s!"${← math args[args.size - 2]!}$ は ${← math args.back!}$-可積分"
  | (``Filter.EventuallyEq, #[α, _, l, f, g]) =>
    -- 片方が λ 式なら点ごとに書く：`ν`-a.e. `y` に対して `f(y) = g(y)`
    if f.isLambda || g.isLambda then
      return ← withLocalDeclD `y α fun y => do
        let fy := (mkApp f y).headBeta
        let gy := (mkApp g y).headBeta
        return s!"${← aeMeasure l}$-a.e. ${← math y}\\in {← space α}$ に対して ${← math fy}={← math gy}$"
    return s!"${← math f}={← math g}$ が ${← aeMeasure l}$-a.e. に成り立つ"
  | (``Filter.Eventually, #[_, p, l]) =>
    let .lam n ty body _ := p | fail "a.e. の中身が λ 式でない"
    let μ ← aeMeasure l
    let st ← get
    if let some (r, st') ← withCoords ty body (fun v _ bd => do
        (do return s!"${μ}$-a.e. ${v}\\in {← space ty}$ に対して {← prop bd}").run st) then
      set st'; return r
    withLocalDeclD n ty fun x => do
      return s!"${μ}$-a.e. ${texName n}\\in {← space ty}$ に対して {← prop (body.instantiate1 x)}"
  | (``Iff, #[a, b]) =>
    match ← mathProp? e with
    | some s => return s
    | none => return s!"次は同値である．\n{enumerate #[← prop a, ← prop b] (if top then #[] else letters)}"
  | (``Monotone, #[_, _, _, _, f]) => seqProp f "単調増加"
  | (``Antitone, #[_, _, _, _, f]) => seqProp f "単調減少"
  | (``StrictMono, #[_, _, _, _, f]) => return s!"${← math f}$ は狭義単調増加"
  | (``IsCompact, #[_, _, K]) => return s!"${← math K}$ は compact"
  | (``IsClosed, #[_, _, F]) => return s!"${← math F}$ は閉集合"
  | (``CauchySeq, args) =>
    let u := args.back!
    let k := if let .lam k _ _ _ := u then k else `n
    withLocalDeclD k (mkConst ``Nat) fun n => do
      return s!"$({← math (mkApp u n).headBeta})_\{{texName k}\\in\\N}$ は Cauchy 列"
  | (``Summable, args) =>
    let some f := args.find? (·.isLambda) | fail "級数の項が λ 式でない"
    let .lam n ty body _ := f | fail "級数の項が λ 式でない"
    withLocalDeclD n ty fun k => do
      return s!"級数 $\\sum_\{{texName n}\\in \\N}{← atom (body.instantiate1 k) 2}$ は収束する"
  | (``MonotoneOn, args) => return s!"${← math args[args.size - 2]!}$ は ${← math args.back!}$ 上で単調増加"
  | (``ContinuousOn, args) => return s!"${← math args[args.size - 2]!}$ は ${← math args.back!}$ 上で連続"
  | (``ConvexOn, args) => return s!"${← math args.back!}$ は ${← math args[args.size - 2]!}$ 上で凸"
  | (``IsOpen, #[_, _, U]) => return s!"${← math U}$ は開集合"
  | (``Set.Countable, #[_, S]) => return s!"${← math S}$ は可算"
  | (``Dense, #[_, _, S]) => return s!"${← math S}$ は稠密"
  | (``BddAbove, #[_, _, S]) => return s!"${← math S}$ は上に有界"
  | (``CompleteSpace, #[α, _]) => return s!"${← space α}$ は完備"
  | (``TopologicalSpace.SeparableSpace, #[α, _]) => return s!"${← space α}$ は可分"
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
    -- `∀ x, 0 ≤ f x` は `f ≥ 0`。束縛変数が二つ以上なら「任意の … に対して」と読む
    if let some f := nonnegFn? e then
      if !e.bindingBody!.isForall then return s!"${← math f}\\geq 0$"
    if let some p ← predM? e then return ← p.render
    if let (``Not, #[q]) := e.getAppFnArgs then
      if let some p ← predM? q then return ← p.render true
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
    -- 「ある閉集合 F と開集合 U が存在して」：続けて束縛する変数を性質とともに述べる
    if !uniq && body.isAppOf ``Exists then
      return ← existsMany #[x] body
    match body.getAppFnArgs with
    | (``And, #[m, rest]) =>
      -- 「ある δ > 0 が存在して」「ある C ≥ 0 が存在して」：残りはその仮定のもとで読む
      if let (``GT.gt, #[_, _, .fvar a, z]) := m.getAppFnArgs then
        if a == x.fvarId! && isZeroLit z then
          return s!"{q} ${← math x}>0$ が存在して，{← withHyps [m] (prop rest)}"
      if let (``LT.lt, #[_, _, z, .fvar a]) := m.getAppFnArgs then
        if a == x.fvarId! && isZeroLit z then
          return s!"{q} ${← math x}>0$ が存在して，{← withHyps [m] (prop rest)}"
      if let (``LE.le, #[_, _, z, .fvar a]) := m.getAppFnArgs then
        if a == x.fvarId! && isZeroLit z then
          return s!"{q} ${← math x}\\geq 0$ が存在して，{← withHyps [m] (prop rest)}"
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
          return s!"{q} ${← math x}\\in\\Prob({← space α})$ が存在して，{joinKatsu rest.toList}"
      -- 先頭の `MeasurableSet x` は束縛の述べ方に吸収する（「ある N ∈ 𝓑(𝒴) が存在して」）
      if let (``MeasurableSet, #[α, _, A]) := cs[0]!.getAppFnArgs then
        if A == x then
          let rest ← (cs.extract 1 cs.size).mapM (prop ·)
          return s!"{q} ${← math x}\\in {← sigma α}$ が存在して，{joinKatsu rest.toList}"
      -- 先頭の `IsCompact K` は「ある compact 集合 K ⊂ 𝒳」，`StrictMono φ` は「ある狭義単調増加な φ」に吸収する
      if let (``IsCompact, #[α, _, K]) := cs[0]!.getAppFnArgs then
        if K == x then
          let rest ← (cs.extract 1 cs.size).mapM (prop ·)
          return s!"{q} compact 集合 ${← math x}\\subset {← space α}$ が存在して，{joinKatsu rest.toList}"
      if let (``StrictMono, #[_, _, _, _, φ]) := cs[0]!.getAppFnArgs then
        if φ == x then
          let rest ← (cs.extract 1 cs.size).mapM (prop ·)
          return s!"{q}狭義単調増加な {← binderDesc x} が存在して，{joinKatsu rest.toList}"
      -- 先頭の `∀ k, s k ∈ S` は「ある S の元の列 (s_k)」に吸収する
      if let .forallE k _ (.app (.app (.app (.app (.app (.const ``Membership.mem _) _) _) _) S) (.app (.fvar v) (.bvar 0))) _ := cs[0]! then
        if v == x.fvarId! && !S.hasLooseBVars then
          let rest ← (cs.extract 1 cs.size).mapM (prop ·)
          let i := texName k
          return s!"{q} ${← math S}$ の元の列 $({← math x}_{i})_\{{i}\\in\\N}$ が存在して，{joinKatsu rest.toList}"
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

/-- `∃ x y …, P₁ ∧ … ∧ Pₙ`：束縛変数の性質（閉集合・開集合・可測）を「ある閉集合 F ⊂ K と開集合 U ⊂ K」に吸収し，
残りの関係は連鎖 `F ⊂ A ⊂ U` にまとめる。 -/
partial def existsMany (xs : Array Expr) (body : Expr) : M String := do
  match body.getAppFnArgs with
  | (``Exists, #[_, .lam n ty b _]) =>
    withLocalDeclD n ty fun y => existsMany (xs.push y) (b.instantiate1 y)
  | _ =>
    let cs := conjuncts body
    let mut used : Array Nat := #[]
    let mut descs : Array String := #[]
    for x in xs do
      let n ← math x
      let α ← match (← whnfR (← inferType x)).getAppFnArgs with
        | (``Set, #[α]) => pure α
        | _ =>
          -- 集合の列 `A : ℕ → Set Ω` で，続く条件 `∀ i, MeasurableSet (A i)` があれば「可測集合の列」
          let mut d := (← binderDesc x).replace "_n)_{n\\in\\N}" "_i)_{i\\in\\N}"
          for i in [:cs.size] do
            if used.contains i then continue
            if let .forallE _ _ (.app (.app (.app (.const ``MeasurableSet _) α') _) (.app y (.bvar 0))) _ := cs[i]! then
              if y == x then
                d := s!"${← space α'}$ の可測集合の列 $({n}_i)_\{i\\in\\N}$"; used := used.push i; break
          descs := descs.push d
          continue
      let mut d := s!"集合 ${n}\\subset {← space α}$"
      for i in [:cs.size] do
        if used.contains i then continue
        match cs[i]!.getAppFnArgs with
        | (``IsClosed, #[_, _, F]) => if F == x then d := s!"閉集合 ${n}\\subset {← space α}$"; used := used.push i; break
        | (``IsOpen, #[_, _, U]) => if U == x then d := s!"開集合 ${n}\\subset {← space α}$"; used := used.push i; break
        | (``IsCompact, #[_, _, K]) => if K == x then d := s!"compact 集合 ${n}\\subset {← space α}$"; used := used.push i; break
        | (``MeasurableSet, #[α', inst, A]) => if A == x then d := s!"${n}\\in {← sigmaOf α' inst}$"; used := used.push i; break
        | _ => pure ()
      descs := descs.push d
    let rest := (List.range cs.size).filter (!used.contains ·) |>.map (cs[·]!) |>.toArray
    let ch ← chainRels rest
    let mut its : Array String := #[]
    for i in [:ch.size] do
      match ch[i]! with
      | some m => its := its.push s!"${m}$"
      | none => pure ()
    -- 連鎖にならなかった命題は文で述べる
    if ch.any (·.isNone) then
      its := #[]
      for c in rest do its := its.push (← prop c)
    if descs.all (·.startsWith "集合") || descs.all (fun d => !d.startsWith "$") then
      return s!"ある{" と".intercalate descs.toList} が存在して，{joinKatsu its.toList}"
    return s!"ある {"，".intercalate descs.toList} が存在して，{joinKatsu its.toList}"

/-- `∀ x₁ … xₙ, H₁ → … → Hₘ → C` を「任意の…に対して，…ならば，C」にする。
束縛変数の直後の仮定 `MeasurableSet x`，`x ∉ N`，`x ∈ S` は束縛の述べ方に吸収する。 -/
partial def forallChain (e : Expr) : M String :=
  forallTelescope e fun xs body => do
    -- 変数より前の仮定（`IsClosed A → ∀ x, …`）は先に「A が閉集合ならば，」と述べる
    let mut nLead := 0
    for x in xs do
      if ← isProp (← inferType x) then nLead := nLead + 1 else break
    if 0 < nLead && nLead < xs.size then
      let rest ← mkForallFVars (xs.extract nLead xs.size) body
      let hs ← (xs.extract 0 nLead).mapM fun h => do prop (← inferType h)
      let pre := if hs.size == 1 then toGa hs[0]! else "，".intercalate hs.toList
      return s!"{pre}{if endsAscii pre then " " else ""}ならば，{← prop rest}"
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
      -- `∀ n, MeasurableSet (A n)`：「Ω の可測集合の列 (A_n)」
      if let .forallE k _ (.app (.app (.app (.const ``MeasurableSet _) α') _) (.app (.fvar v) (.bvar 0))) _ := t then
        if fresh v then
          absorbed := absorbed.insert v (.raw s!"${← space α'}$ の可測集合の列 $({texName (← v.getDecl).userName}_{texName k})_\{{texName k}\\in\\N}$")
          continue
      -- `∀ i, U i が開集合`：「開集合の族 (U_i)_{i ∈ I}」
      if let .forallE k dom b _ := t then
        if let .app (.fvar v) (.bvar 0) := b.getAppArgs.back?.getD (.bvar 1) then
          if fresh v then
            let p? ← withLocalDeclD k dom fun i => predM? (b.instantiate1 i)
            if let some p := p? then
              if p.pre == "" && p.post == "" then
                absorbed := absorbed.insert v (.raw s!"{p.term}の族 $({texName (← v.getDecl).userName}_{texName k})_\{{texName k}\\in {← space dom}}$")
                continue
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
      | (``HasSubset.Subset, #[_, _, .fvar a, _]) =>
        if fresh a then absorbed := absorbed.insert a (.raw s!"${← math t}$"); continue
      | (``LE.le, #[α, _, l, r]) =>
        if let .fvar a := r then
          if fresh a && isZeroLit l then absorbed := absorbed.insert a (.raw s!"${texName (← a.getDecl).userName}\\geq 0$"); continue
        if let .fvar a := l then
          if fresh a && (← whnfR α).isAppOf ``Set then absorbed := absorbed.insert a (.raw s!"${← math t}$"); continue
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
    -- 値が測度の族のときだけまとめる（`D` の元の列などはまとめない）
    let isMeasFam ← if fams.size == 2 then
        pure ((← whnfR famTypes[0]!).bindingBody!.isAppOf ``MeasureTheory.Measure) else pure false
    let merge := fams.size == 2 && famTypes[0]! == famTypes[1]! && isMeasFam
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
      | none =>
        let vt ← whnfR (← inferType v)
        if !vt.isForall && (vt.isFVar || vt.isConst || vt.isAppOf ``ContinuousMap) then
          parts := parts.push (.mem #[texName (← v.fvarId!.getDecl).userName] (← space vt))
        else parts := parts.push (.raw (← binderDesc v))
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
      -- 全称の仮定 `(∀ x, P x) → Q` は「任意の x に対して P(x) が成り立つならば」とし，
      -- 量化子の範囲が「ならば」の後ろまで及ぶ読み（∀ x, P x → Q）にしない
      -- 存在の仮定 `(∃ x, P x) → Q` も同じく「ある x が存在して P(x) が成り立つならば」とする
      for (isQ, pre, sep, sep') in [(prem[0]!.isForall, "任意の", "に対して，", "に対して"),
          (prem[0]!.isAppOf ``Exists, "ある", "が存在して，", "が存在して")] do
        if isQ && h.startsWith pre then
          if let d :: rest@(_ :: _) := h.splitOn sep then
            let b := sep.intercalate rest
            if !b.contains '\n' then
              let b := if b.endsWith "が成り立つ" then b else s!"{b}{if endsAscii b then " " else ""}が成り立つ"
              return s!"{head}{d}{sep'} {b}ならば，{concl}"
      let h := toGa h
      return s!"{head}{h}{if endsAscii h then " " else ""}ならば，{concl}"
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
  if only [``NormedAddCommGroup, `RealInner] then return "実内積空間"
  if only [``MetricSpace, ``CompactSpace, ``Nonempty] then return "空でない compact 距離空間"
  if only [``MetricSpace, ``CompactSpace] then return "compact 距離空間"
  if only [``AddCommGroup, `RealModule] then return "実ベクトル空間"
  if only [``MetricSpace, ``CompactSpace, ``Nonempty, ``MeasurableSpace] then
    return "σ-代数を備えた空でない compact 距離空間"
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


def toSuru (hyp : String) : String :=
  if endsAscii hyp then " とする" else "とする"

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
          else if c == ``_root_.Module then
            if (← whnfR t.getAppArgs[0]!).isConstOf ``Real then pure `RealModule
            else fail "実でない加群"
          else pure c
        match t.getAppArgs.find? (·.isFVar) with
        | some (.fvar a) =>
          let onSet ← t.getAppArgs.anyM fun y => do
            if let .fvar b := y then return (← whnfR (← b.getType)).isAppOf ``Set else return false
          if !onSet && (← whnfR (← a.getType)).isSort then
            classes := classes.insert a ((classes.getD a #[]).push c)
        | _ => fail s!"型クラス {← ppExpr t}"
  -- 仮定 `m = generateFrom 𝒞`（`m` は空間の σ-代数の変数）：空間は「集合」，σ-代数は `σ(𝒞)` と読む
  let mut ovHyps : Std.HashSet FVarId := {}
  for x in xs do
    let t ← whnfR (← x.fvarId!.getDecl).type
    if let (``Eq, #[ty, .fvar m, rhs]) := t.getAppFnArgs then
      if let (``MeasurableSpace, #[.fvar a]) := (← whnfR ty).getAppFnArgs then
        if rhs.isAppOf ``MeasurableSpace.generateFrom then
          let _ := m
          classes := classes.insert a ((classes.getD a #[]).filter (· != ``MeasurableSpace))
          let σ ← sigmaOf (.fvar a) rhs
          modify fun st => { st with sigmaOv := st.sigmaOv.push (.fvar a, σ) }
          ovHyps := ovHyps.insert x.fvarId!
  let mut h : Hyp := {}
  for a in spaces do
    let kind ← spaceKind (classes.getD a #[])
    let subj ← if kind == "可測空間" && !(← isTopological (.fvar a)) then
        pure s!"({← space (.fvar a)},{← sigma (.fvar a)})"
      else space (.fvar a)
    h := h.add (.wo #[subj] kind)
  -- 仮定 `x ∈ S`，`a ≤ x`，`x ⊂ S` などで述べられる変数は，型だけの宣言を省く
  let mut described : Std.HashSet FVarId := {}
  -- 変数を述べる不等式の仮定（`1 ≤ p`，`0 < ε`）。条件を列挙するときも宣言と並べて残す
  let mut describers : Std.HashSet FVarId := {}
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
      -- 両辺が変数（`x ≤ y`）なら右辺の型の宣言は省かない
      else if let .fvar a := r then
        if !l.isFVar then described := described.insert a; describers := describers.insert x.fvarId!
    | (``HasSubset.Subset, #[_, _, .fvar a, _]) => described := described.insert a
    | (``LT.lt, #[_, _, l, .fvar a]) =>
      if !l.isFVar then described := described.insert a; describers := describers.insert x.fvarId!
    | (``MeasurableSet, #[_, _, .fvar a]) => described := described.insert a
    | (``Measurable, #[_, _, _, _, .fvar f]) =>
      adj := adj.insert f ((adj.getD f #[]).push "可測"); used := used.insert x.fvarId!
    | (``Set.Nonempty, #[_, .fvar a]) =>
      adj := adj.insert a (#["空でない"] ++ adj.getD a #[]); used := used.insert x.fvarId!
    | (``IsClosed, #[_, _, .fvar a]) =>
      adj := adj.insert a ((adj.getD a #[]).push "閉集合"); used := used.insert x.fvarId!
    | (``IsOpen, #[_, _, .fvar a]) =>
      adj := adj.insert a ((adj.getD a #[]).push "開集合"); used := used.insert x.fvarId!
    | (``IsCompact, #[_, _, .fvar a]) =>
      adj := adj.insert a ((adj.getD a #[]).push "compact 集合"); used := used.insert x.fvarId!
    | (`Wasserstein.IsPiSystemTex, #[_, .fvar a]) =>
      adj := adj.insert a ((adj.getD a #[]).push "$\\pi$-系"); used := used.insert x.fvarId!
    | (`Wasserstein.IsLambdaSystem, #[_, .fvar a]) =>
      adj := adj.insert a ((adj.getD a #[]).push "$\\lambda$-系"); used := used.insert x.fvarId!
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
    if !t.isForall then
      if (← isClass? t).isSome then continue
    if used.contains x.fvarId! || ovHyps.contains x.fvarId! then continue
    if described.contains x.fvarId! && !probs.contains x.fvarId! then continue
    if ← isProp t then
      if let some ν := definingHyp? t then h := h.add (.raw (← definingDesc ν t))
      else if let some v := probFamily? t then h := h.add (.raw (← probFamilyDesc (.fvar v)))
      else if let (``Membership.mem, #[_, _, _, S, .fvar a]) := t.getAppFnArgs then
        h := h.add (.mem #[texName (← a.getDecl).userName] (← math S))
      else if let (``MeasurableSet, #[α, inst, .fvar a]) := t.getAppFnArgs then
        h := h.add (.mem #[texName (← a.getDecl).userName] (← sigmaOf α inst))
      else if displayHyp? t && (← (try discard (displayDesc t); pure true catch _ => pure false : M Bool)) then
        h := { h with displays := h.displays.push (← displayDesc t) }
      else
        -- 積分を含む式の条件は別行立てにまとめる
        let m ← if t.isForall then pure none else try pure (some (← math t)) catch _ => pure none
        match m with
        | some m => if hasInt m then h := { h with displays := h.displays.push m }
                    else if describers.contains x.fvarId! then h := h.add (.raw s!"${m}$")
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
          let ov := (← get).sigmaOv.find? (·.1 == α)
          let on ← match ov with
            | some (_, σ) => pure s!"({← space α},{σ})"
            | none => space α
          h := h.add (.wo #[n] s!"${on}$ 上の{fin}")
      | (``Real, #[]) => h := h.add (.mem #[n] "\\R")
      | (``Set, #[α]) =>
        match (← whnfR α).getAppFnArgs with
        | (``MeasureTheory.Measure, #[β, _]) => h := h.add (.wo #[n] s!"${← space β}$ 上の測度の集合")
        | (``Set, #[β]) =>
          -- 「𝒞 を Ω 上の π-系」
          match as.find? (fun a => a.startsWith "$") with
          | some w => h := h.add (.wo #[n] s!"${← space β}$ 上の{spaced w}")
          | none => h := h.add (.wo #[n] s!"${← space β}$ の部分集合族")
        | _ =>
          -- 「F を 𝒳 の空でない閉集合」
          let pre := String.join (as.filter (· == "空でない")).toList
          let noun := match as.find? (fun a => a == "閉集合" || a == "開集合" || a == "compact 集合") with
            | some w => w
            | none => "部分集合"
          if as.isEmpty then h := h.add (.raw (← binderDesc x))
          else h := h.add (.wo #[n] s!"${← space α}$ の{spaced (pre ++ (if pre == "" then noun else spaced noun))}")
      | (``LinearMap, args) =>
        let kind := if as.contains "有界" then "有界線形汎関数" else "線形写像"
        h := h.add (.wo #[s!"{n}\\colon {← space args[5]!}\\to {← space args[6]!}"] kind)
      | _ =>
        if t.isFVar then h := h.add (.mem #[n] (← space t))
        else if ← isSeqType t then
          -- 列：測度の列，関数の列
          let b ← whnfR t.bindingBody!
          match b.getAppFnArgs with
          | (``MeasureTheory.Measure, #[α, _]) =>
            h := h.add (.wo #[s!"({n}_k)_\{k\\in\\N}"] s!"${← space α}$ 上の測度の列")
          | _ =>
            if !b.isForall then
              if b.isConstOf ``Real then h := h.add (.wo #[s!"({n}_k)_\{k\\in\\N}"] "実数列")
              else h := h.add (.wo #[s!"({n}_n)_\{n\\in\\N}"] s!"${← space b}$ の点列")
              continue
            let .forallE _ a c _ := b | fail s!"列の型 {← ppExpr t}"
            let noun := if as.contains "可測" then "可測関数" else "関数"
            h := h.add (.wo #[s!"({n}_n)_\{n\\in\\N}"] s!"${← space a}$ から ${← space c}$ への{noun}の列")
        else if ← (do
            match t with
            | .forallE _ _ b _ => return !(← whnfR b).isAppOf ``MeasureTheory.Measure
            | _ => return false : M Bool) then
          -- 関数 `f : X → ℝ`：「$f\colon X\to\R$ を μ-可積分な非負可測関数」
          let .forallE _ a b _ := t | unreachable!
          if b.isProp then h := h.add (.wo #[n] s!"${← space a}$ 上の性質"); continue
          let pre := String.join (as.filter (· != "可測")).toList
          let noun := if as.contains "可測" then "可測関数" else "関数"
          h := h.add (.wo #[s!"{n}\\colon {← space a}\\to {← space b}"] (pre ++ noun))
        else h := h.add (.raw (← binderDesc x))
  return h

/-- 仮定の文。∀ を含む条件があれば (a)，(b)，… と列挙し，別行立ての条件は「が成り立つとする」で受ける。 -/
def hypText (h : Hyp) : String :=
  let enum := h.parts.any (·.2 == some true)
  let conds := h.parts.filterMap fun (p, c) => match p, c with
    | .raw s, some _ => some s
    | _, _ => none
  let decls := renderParts (if enum then h.parts.filterMap (fun (p, c) => if c.isNone then some p else none)
    else h.parts.map (·.1))
  let shi := if endsAscii decls then " とし，" else "とし，"
  if enum && conds.size == 1 && h.displays.isEmpty then
    let c := conds[0]!
    s!"{decls}{shi}{c}{toSuru c}．"
  else if enum then
    let items := conds ++ h.displays.map (s!"\n\\[\n  {·}\n\\]\nが成り立つ")
    s!"{decls}{shi}次をみたすとする．\n{enumerate items letters}\n"
  else if h.displays.isEmpty then s!"{decls}{toSuru decls}．"
  else
    let disp := ",\\qquad\n  ".intercalate h.displays.toList
    s!"{decls}{shi}\n\\[\n  {disp}\n\\]\nが成り立つとする．"

/-- 文末。述語（「は tight」「は Borel 可測」）で終わるなら「である」を補う。 -/
def finish (c : String) : String :=
  if c.endsWith "\\end{enumerate}" then ""
  else if c.endsWith "成り立つ" || c.endsWith "する" || c.back == '$' then "．"
  else if endsAscii c then " である．"
  else "である．"

/-- 定理の主張を tex にする：仮定の文と「このとき」以下の結論。 -/
def theoremTex (ty : Expr) : M String := do
  forallTelescope ty fun xs concl => do
    let h ← binderParts xs
    let c ← prop concl (top := true)
    -- 結論に現れた包含写像 `i\colon K\to\mathcal{X}` を宣言する
    let h := (← get).incl.foldl (fun h d => h.add (.wo #[d] "包含写像")) h
    let hyp := hypText h
    let stop := finish c
    if h.parts.isEmpty && h.displays.isEmpty then
      if c.startsWith "\\begin" then return s!"次が成り立つ．\n{c}"
      return s!"{c}{stop}"
    let sep := if c.startsWith "\\begin" then "\n" else ""
    return s!"{hyp}このとき，{sep}{c}{stop}"

/-- 定義を tex にする。内包表記なら `\{π ∈ 𝒫(T) \mid …\}` または条件の列挙，
命題なら「… であるとは，… が成り立つことをいう」，それ以外は `head := 本体`。 -/
def defTex (name : Name) (val : Expr) : M String := do
  lambdaTelescope val fun xs body => do
    let intro := hypText (← binderParts xs)
    let app := mkAppN (← mkConstWithLevelParams name) xs
    let head ← if (← predM? app).isSome then pure "" else math app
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
            | _ => pure (s!"{← math π}\\in {← space ty}", cs)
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
        let tail := if c.back == '$' then " が成り立つことをいう．"
          else if c.endsWith "る" || c.endsWith "つ" then "ことをいう．" else "であることをいう．"
        -- 述語の定義は「ℱ が tight であるとは」「(f_n) が f に各点収束するとは」。定義される語は太字にする
        let (subj, toha, nota) ← match ← predM? app with
          | some p => pure (s!"${← subjTex p.subj}$ が{spaced (p.pre ++ s!"\\textbf\{{p.term}}")}{p.post}",
              (if p.post != "" then "とは" else "であるとは"), p.symb)
          | none => pure (s!"${head}$ ", "であるとは", none)
        let nota := match nota with
          | some n => s!"\nこのとき，${n}$ と書く．"
          | none => ""
        if c.startsWith "\\begin{enumerate}" then return s!"{intro}{subj}{toha}，次が成り立つことをいう．\n{c}{nota}"
        return s!"{intro}{subj}{toha}，{c}{tail}{nota}"
      -- 関数の定義は点ごとに `f(x) := …`（`x ∈ T`）
      if let .forallE n dom _ _ ← whnfR (← inferType body) then
        return ← withLocalDeclD (if n.isAnonymous || n.hasMacroScopes then `x else n) dom fun x => do
          let hx ← math (mkApp app x)
          let bx := (mkApp body x).headBeta
          let rhs ← match bx.getAppFnArgs with
            | (``Set.indicator, #[_, _, _, A, f, _]) =>
              unless isConstOne f do fail "値が 1 でない指示関数"
              pure s!"\\begin\{cases}\n    1 & ({← math x}\\in {← math A}),\\\\\n    0 & ({← math x}\\notin {← math A})\n  \\end\{cases}"
            | _ => math bx
          return s!"{intro}\n\\[\n  {hx}:={rhs}\\qquad({← math x}\\in {← space dom})\n\\]\nと定める．"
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
