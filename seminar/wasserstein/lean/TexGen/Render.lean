import Mathlib

/-!
# Lean の主張から tex の主張を生成する（試作）

宣言の型（定理）または本体（定義）を，tex の数式と日本語の定型句に変換する。

* 論理構造：`∀`・`→` は「任意の…に対して」「…ならば」，`∃` は「ある…が存在して」，
  `∧` は列挙または「かつ」に変換する。
* 定数：下の対応表で LaTeX に変換する。**対応表にない定数が現れたら失敗する**ので，
  変換器が黙って意味を落とすことはない（`ofReal` のような変換も対応表に明示する）。
* 型クラスの仮定は型ごとにまとめ，`MetricSpace`＋`CompleteSpace`＋`SeparableSpace`＋
  `MeasurableSpace`＋`BorelSpace` を「Polish 空間」のように読む。
-/

open Lean Meta Elab Command

namespace TexGen

/-- 変数名を LaTeX にする（ギリシャ文字・添字・`lam` → `\lambda`）。 -/
def texName (n : Name) : String :=
  let s := n.eraseMacroScopes.toString
  let base := (s.takeWhile (fun c => c != '\'')).toString
  let primes := (s.drop base.length).toString
  let greek : List (String × String) := [
    ("μ", "\\mu"), ("ν", "\\nu"), ("π", "\\pi"), ("σ", "\\sigma"), ("ξ", "\\xi"), ("η", "\\eta"),
    ("ρ", "\\rho"), ("γ", "\\gamma"), ("ε", "\\varepsilon"), ("δ", "\\delta"), ("φ", "\\varphi"),
    ("lam", "\\lambda"), ("x₀", "x_0"), ("x₀", "x_0")]
  let base := match greek.lookup base with
    | some t => t
    | none => base.replace "₀" "_0" |>.replace "₁" "_1" |>.replace "₂" "_2"
  base ++ primes

/-- 型変数の名前（`X` → `\mathcal{X}`）。 -/
def spaceName (n : Name) : String :=
  let s := n.eraseMacroScopes.toString
  if s.length == 1 && s.all Char.isUpper && s != "K" then s!"\\mathcal\{{s}}" else s

/-- 生成中の状態：型変数ごとの型クラス仮定。 -/
structure St where
  /-- 直前に列挙した存在の条件（束縛変数について抽象化したもの）と，その位置（列挙の番号）。
  一意性の仮定が同じ条件なら「1 の条件 (a)，(b)」と参照する。 -/
  conds : Array Expr := #[]
  condsItem : Nat := 0
  /-- いま書いている最上位の列挙の番号 -/
  curItem : Nat := 0

abbrev M := StateRefT St MetaM

def fail {α} (msg : String) : M α := throwError m!"TexGen: {msg}"

/-- 型を空間の記号にする（`X × Y` → `\mathcal{X}\times\mathcal{Y}`）。 -/
partial def space (ty : Expr) : M String := do
  let ty ← whnfR ty
  match ty with
  | .fvar id => return spaceName (← id.getDecl).userName
  | _ =>
    match ty.getAppFnArgs with
    | (``Prod, #[a, b]) => return s!"{← space a}\\times {← space b}"
    | (``Real, #[]) => return "\\R"
    | (``Nat, #[]) => return "\\N"
    | _ => fail s!"空間として読めない型 {← ppExpr ty}"

/-- 集合の型 `Set X` から台の空間を取り出す。 -/
def spaceOfSet (s : Expr) : M String := do
  match (← whnfR (← inferType s)).getAppFnArgs with
  | (``Set, #[α]) => space α
  | _ => fail "集合ではない"

mutual

/-- 数式（数式モードの LaTeX）。 -/
partial def math (e : Expr) : M String := do
  let e := e.headBeta
  if let .fvar id := e then return texName (← id.getDecl).userName
  if let some n := e.rawNatLit? then return toString n
  -- 変数の関数適用：測度族 `λ y` は添字 `λ_y`
  if let .fvar _ := e.getAppFn then
    if e.getAppNumArgs == 1 then return ← measureName e
    fail s!"変数の多変数適用 {← ppExpr e}"
  match e.getAppFnArgs with
  | (``OfNat.ofNat, #[_, n, _]) => math n
  | (``Set.univ, #[α]) => space α
  | (``SProd.sprod, #[_, _, _, _, a, b]) => return s!"{← math a}\\times {← math b}"
  | (``HPow.hPow, #[_, _, _, _, a, b]) => return s!"{← atom a}^\{{← math b}}"
  | (``HDiv.hDiv, #[_, _, _, _, a, b]) => return s!"{← math a}/{← atom b}"
  | (``HMul.hMul, #[_, _, _, _, a, b]) => return s!"{← math a}\\,{← math b}"
  | (``HAdd.hAdd, #[_, _, _, _, a, b]) => return s!"{← math a}+{← math b}"
  | (``Eq, #[_, a, b]) => return s!"{← math a}={← math b}"
  | (``LE.le, #[_, _, a, b]) => return s!"{← math a}\\leq {← math b}"
  | (``LT.lt, #[_, _, a, b]) => return s!"{← math a}<{← math b}"
  | (``Membership.mem, #[_, _, _, s, a]) => return s!"{← math a}\\in {← math s}"
  | (``Not, #[p]) =>
    match p.getAppFnArgs with
    | (``Membership.mem, #[_, _, _, s, a]) => return s!"{← math a}\\notin {← math s}"
    | (``Eq, #[_, a, b]) => return s!"{← math a}\\neq {← math b}"
    | _ => fail s!"否定 {← ppExpr p}"
  | (``Dist.dist, #[_, _, a, b]) => return s!"d({← math a},{← math b})"
  -- 測度の値 `μ A`，測度族 `λ y`
  | (``DFunLike.coe, #[_, _, _, _, μ, A]) => return s!"{← measureName μ}({← math A})"
  -- 本形式化の定義（Defs.lean）
  | (`Wasserstein.Couplings, #[_, _, _, _, μ, ν]) => return s!"\\Couplings({← math μ},{← math ν})"
  | (`Wasserstein.Prob, #[α, _]) => return s!"\\Prob({← space α})"
  | (`Wasserstein.Pp, #[α, _, _, p, x₀]) =>
    -- 基点 x₀ を落とさず明示する
    return s!"\\Pp\{{← math p}}({← space α};{← math x₀})"
  | (`Wasserstein.Wp, #[_, _, _, p, μ, ν]) => return s!"\\Wass_\{{← math p}}({← math μ},{← math ν})"
  | (`Wasserstein.cost, #[α, _, _, p, π]) =>
    return s!"\\int_\{{← space α}\\times {← space α}}d(x,y)^\{{← math p}}\\,\\d {← math π}(x,y)"
  -- 非負関数の積分 `∫⁻ y in B, f y ∂ν`
  | (``MeasureTheory.lintegral, #[_, _, μ, f]) => lintegral μ f
  -- 像測度 `μ ∘ T⁻¹`
  | (``MeasureTheory.Measure.map, #[_, _, _, _, T, μ]) => return s!"{← atom μ}\\circ {← fnName T}^\{-1}"
  | (c, _) => fail s!"対応表にない定数 {c}（式 {← ppExpr e}）"

/-- 括弧が必要なら付ける。 -/
partial def atom (e : Expr) : M String := do
  let s ← math e
  if e.headBeta.isFVar || e.headBeta.isAppOf ``OfNat.ofNat then return s
  else if (s.splitOn "\\int").length > 1 then return s!"\\biggl({s}\\biggr)"
  else return s!"({s})"

/-- 測度（または測度族の値 `λ y`）の名前。 -/
partial def measureName (μ : Expr) : M String := do
  match μ.headBeta with
  | .fvar id => return texName (← id.getDecl).userName
  | .app (.fvar id) y => return s!"{texName (← id.getDecl).userName}_\{{← math y}}"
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
  let .lam n ty body _ := f | fail "被積分関数が λ 式でない"
  withLocalDeclD n ty fun y => do
    let b ← math (body.instantiate1 y)
    let domS ← match dom with
      | some B => math B
      | none => space ty
    return s!"\\int_\{{domS}}{b}\\,\\d {← atom ν}({texName n})"

end

/-- 束縛変数を「`x ∈ 𝒳`」の形で述べる（測度族・集合などは型に応じて）。 -/
def binderDesc (x : Expr) : M String := do
  let n := texName (← x.fvarId!.getDecl).userName
  let ty ← whnfR (← inferType x)
  match ty.getAppFnArgs with
  | (``Set, #[α]) => return s!"集合 ${n}\\subset {← space α}$"
  | (``MeasureTheory.Measure, #[α, _]) => return s!"${n}$（${← space α}$ 上の測度）"
  | _ =>
    if ty.isForall then
      let .forallE _ a b _ := ty | unreachable!
      match b.getAppFnArgs with
      | (``MeasureTheory.Measure, #[α, _]) =>
        return s!"測度の族 $({n}_y)_\{y\\in {← space a}}$（${n}_y$ は ${← space α}$ 上の測度）"
      | _ => fail s!"束縛変数の型 {← ppExpr ty}"
    else return s!"${n}\\in {← space ty}$"

/-- `∀ y, IsProbabilityMeasure (v y)` なら `v` を返す（確率測度の族）。 -/
def probFamily? (e : Expr) : Option FVarId :=
  match e with
  | .forallE _ _ body _ =>
    match body.getAppFnArgs with
    | (``MeasureTheory.IsProbabilityMeasure, #[_, _, .app (.fvar v) (.bvar 0)]) => some v
    | _ => none
  | _ => none

def letters : Array String := #["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]

/-- 日本語の語句で数式を挟む。数式（`$`）に接する側にだけ空白を入れる。 -/
def wrap (pre mid post : String) : String :=
  let l := if mid.startsWith "$" then " " else ""
  let r := if mid.endsWith "$" then " " else ""
  s!"{pre}{l}{mid}{r}{post}"

/-- 連言を並べた配列にする。 -/
partial def conjuncts (e : Expr) : Array Expr :=
  match e.headBeta.getAppFnArgs with
  | (``And, #[a, b]) => #[a] ++ conjuncts b
  | _ => #[e]

def enumerate (items : Array String) : String :=
  "\\begin{enumerate}\n" ++ String.join (items.toList.map (s!"  \\item {·}\n")) ++ "\\end{enumerate}"

mutual

/-- 確率測度の族 `(λ_y)_{y ∈ 𝒴}`，`λ_y ∈ 𝒫(𝒳)`。 -/
partial def probFamilyDesc (x : Expr) : M String := do
  let n := texName (← x.fvarId!.getDecl).userName
  let t ← whnfR (← inferType x)
  let .forallE _ a b _ := t | fail "族ではない"
  match b.getAppFnArgs with
  | (``MeasureTheory.Measure, #[α, _]) =>
    return s!"確率測度の族 $({n}_y)_\{y\\in {← space a}}$（${n}_y\\in\\Prob({← space α})$）"
  | _ => fail "測度の族ではない"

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
    if its.size > 2 then return enumerate its
    else return "，かつ".intercalate its.toList
  | (``Exists, #[_, .lam n ty body _]) =>
    withLocalDeclD n ty fun x => do
      let body := body.instantiate1 x
      match body.getAppFnArgs with
      | (``And, #[m, q]) =>
        if m.isAppOf ``Membership.mem then
          return s!"ある ${← math m}$ が存在して，{← prop q}"
        let cs := conjuncts body
        -- 先頭の `∀ y, IsProbabilityMeasure (x y)` は「確率測度の族」として束縛の述べ方に吸収し，
        -- 残りの条件を (a)，(b)，… と列挙して記録する
        if probFamily? cs[0]! == some x.fvarId! then
          let rest := cs.extract 1 cs.size
          let its ← rest.mapM (prop ·)
          let st ← get
          set { st with conds := ← rest.mapM (mkLambdaFVars #[x] ·), condsItem := st.curItem }
          return s!"{wrap "次をみたす" (← probFamilyDesc x) "が存在する．"}\n{enumerate its}"
        -- 先頭の `MeasurableSet x` は束縛の述べ方に吸収する（「ある N ∈ 𝓑(𝒴) が存在して」）
        if let (``MeasurableSet, #[α, _, A]) := cs[0]!.getAppFnArgs then
          if A == x then
            let rest ← (cs.extract 1 cs.size).mapM (prop ·)
            return s!"ある ${← math x}\\in\\Borel({← space α})$ が存在して，{"，かつ".intercalate rest.toList}"
        if cs.size > 2 then
          return s!"{wrap "次をみたす" (← binderDesc x) "が存在する．"}\n{enumerate (← cs.mapM (prop ·))}"
        return s!"{wrap "ある" (← binderDesc x) "が存在して，"}{← prop body}"
      | _ => return s!"{wrap "ある" (← binderDesc x) "が存在して，"}{← prop body}"
  | (``MeasureTheory.IsProbabilityMeasure, #[_, _, μ]) => return s!"${← measureName μ}$ は確率測度"
  | (``Measurable, #[_, _, _, _, f]) =>
    let .lam n ty body _ := f.headBeta | fail "可測性の対象が λ 式でない"
    withLocalDeclD n ty fun y => do
      return s!"${texName n}\\mapsto {← math (body.instantiate1 y)}$ は Borel 可測"
  | (``MeasurableSet, #[α, _, A]) => return s!"${← math A}\\in\\Borel({← space α})$"
  | _ =>
    if e.isForall then return ← forallChain e
    let m ← math e
    -- 積分を含む式は別行立てにする
    if (m.splitOn "\\int").length > 1 then return s!"\n\\[\n  {m}\n\\]\nが成り立つ"
    return s!"${m}$"

/-- `∀ x₁ … xₙ, H₁ → … → Hₘ → C` を「任意の…に対して，…ならば，C」にする。
束縛変数の直後の仮定 `MeasurableSet x`，`x ∉ N` は束縛の述べ方に吸収する。 -/
partial def forallChain (e : Expr) : M String :=
  forallTelescope e fun xs body => do
    let mut vars : Array Expr := #[]
    let mut prem : Array Expr := #[]
    let mut descs : Array String := #[]
    let mut absorbed : Std.HashSet FVarId := {}
    for x in xs do
      let t ← inferType x
      if !(← isProp t) then vars := vars.push x; continue
      -- 束縛変数についての仮定を吸収する
      if let some v := probFamily? t then
        if vars.any (· == .fvar v) && !absorbed.contains v then absorbed := absorbed.insert v; continue
      match t.getAppFnArgs with
      | (``MeasurableSet, #[_, _, .fvar a]) =>
        if vars.any (· == .fvar a) && !absorbed.contains a then absorbed := absorbed.insert a; continue
      | (``Not, #[m]) =>
        if let (``Membership.mem, #[_, _, _, _, .fvar a]) := m.getAppFnArgs then
          if vars.any (· == .fvar a) && !absorbed.contains a then
            absorbed := absorbed.insert a
            descs := descs.push s!"${← math t}$"
            continue
      | _ => pure ()
      prem := prem.push t
    -- 確率測度の族が二つ並ぶときは「確率測度の族 (λ_y), (λ'_y)」とまとめる
    let fams ← vars.filterM fun v => do
      return absorbed.contains v.fvarId! && (← whnfR (← inferType v)).isForall
    let famTypes ← fams.mapM fun v => inferType v
    let merge := fams.size == 2 && famTypes[0]! == famTypes[1]!
    for v in vars do
      if absorbed.contains v.fvarId! then
        let t ← whnfR (← inferType v)
        match t.getAppFnArgs with
        | (``Set, #[α]) => descs := descs.push s!"${← math v}\\in\\Borel({← space α})$"
        | _ =>
          if !t.isForall then pure ()
          else if !merge then descs := descs.push (← probFamilyDesc v)
          else if v == fams[0]! then
            let .forallE _ a b _ := t | pure ()
            let ns ← fams.mapM fun f => return texName (← f.fvarId!.getDecl).userName
            let α := b.getAppArgs[0]!
            descs := descs.push s!"確率測度の族 $({ns[0]!}_y)_\{y\\in {← space a}}$，$({ns[1]!}_y)_\{y\\in {← space a}}$（${ns[0]!}_y,{ns[1]!}_y\\in\\Prob({← space α})$）"
      else descs := descs.push (← binderDesc v)
    let concl ← prop body
    let head := if descs.isEmpty then "" else wrap "任意の" ("，".intercalate descs.toList) "に対して，"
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
              let refs := ", ".intercalate ((List.range k).map (letters[·]!))
              return s!"{head}${← math a}$ と ${← math b}$ がともに {st.condsItem} の条件 {refs.replace ", " "，"} をみたすならば，{concl}"
            let items ← (prem.extract 0 k).mapM (prop ·)
            return s!"{head}${← math a}$ と ${← math b}$ がともに次をみたすとする．\n{enumerate items}\nこのとき，{concl}"
    if prem.size == 1 then return s!"{head}{← prop prem[0]!} ならば，{concl}"
    return s!"{head}次がすべて成り立つとする．\n{enumerate (← prem.mapM (prop ·))}\nこのとき，{concl}"

end

/-- 型変数の型クラス仮定を空間の種類として読む。対応表にない組合せは失敗する。 -/
def spaceKind (cs : Array Name) : M String := do
  let has (c : Name) := cs.contains c
  let polish := has ``MetricSpace && has ``CompleteSpace && has ``TopologicalSpace.SeparableSpace &&
    has ``MeasurableSpace && has ``BorelSpace
  if polish && cs.size == 5 then return "Polish 空間"
  if has ``MeasurableSpace && cs.size == 1 then return "可測空間"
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
    return s!"${νn}$ を\n\\[\n  {← math e}\\qquad({← math B}\\in\\Borel({← space α}))\n\\]\nで定まる ${← space α}$ 上の測度"

/-- 英字で始まる語の前にだけ空白を入れる（「を Polish 空間」「を可測空間」）。 -/
def spaced (w : String) : String :=
  if w.front.isAlpha && w.front.toNat < 128 then " " ++ w else w

/-- 定理の主張を tex にする：仮定の文と「このとき」以下の結論。 -/
def theoremTex (ty : Expr) : M String := do
  forallTelescope ty fun xs concl => do
    let mut spaces : Array (FVarId × Name) := #[]
    let mut parts : Array String := #[]
    let mut probs : Std.HashSet FVarId := {}
    -- 1 周目：型変数と型クラス仮定を集める
    let mut classes : Std.HashMap FVarId (Array Name) := {}
    for x in xs do
      let d ← x.fvarId!.getDecl
      let t ← whnfR d.type
      if t.isSort then spaces := spaces.push (x.fvarId!, d.userName)
      else if let some c ← isClass? t then
        -- 確率測度の仮定は最後の引数（測度），空間の仮定は最初の変数の引数（空間）について
        if c == ``MeasureTheory.IsProbabilityMeasure then
          match t.getAppArgs.back? with
          | some (.fvar a) => probs := probs.insert a
          | _ => throwError "TexGen: 型クラス {t}"
        else
          match t.getAppArgs.find? (·.isFVar) with
          | some (.fvar a) => classes := classes.insert a ((classes.getD a #[]).push c)
          | _ => throwError "TexGen: 型クラス {t}"
    for (a, n) in spaces do
      parts := parts.push s!"${spaceName n}$ を{spaced (← spaceKind (classes.getD a #[]))}"
    -- 仮定 `x ∈ S`，`a ≤ x` で述べられる変数は，型だけの宣言を省く（仮定の文がその変数を導入する）
    let mut described : Std.HashSet FVarId := {}
    for x in xs do
      let t ← whnfR (← x.fvarId!.getDecl).type
      if !(← isProp t) then continue
      if let some ν := definingHyp? t then described := described.insert ν
      match t.getAppFnArgs with
      | (``Membership.mem, #[_, _, _, _, .fvar a]) => described := described.insert a
      | (``LE.le, #[_, _, _, .fvar a]) => described := described.insert a
      | _ => pure ()
    -- 2 周目：データと仮定
    for x in xs do
      let d ← x.fvarId!.getDecl
      let t ← whnfR d.type
      if t.isSort || (← isClass? t).isSome then continue
      if described.contains x.fvarId! && !probs.contains x.fvarId! then continue
      if ← isProp t then
        if let some ν := definingHyp? t then parts := parts.push (← definingDesc ν t)
        else parts := parts.push (← prop t)
      else
        match t.getAppFnArgs with
        | (``MeasureTheory.Measure, #[α, _]) =>
          if probs.contains x.fvarId! then
            parts := parts.push s!"${texName d.userName}\\in\\Prob({← space α})$"
          else parts := parts.push s!"${texName d.userName}$ を ${← space α}$ 上の測度"
        | _ => parts := parts.push (← binderDesc x)
    let hyp := "，".intercalate parts.toList
    let c ← prop concl (top := true)
    -- 列挙で終わるときは句点を付けない
    let stop := if c.endsWith "\\end{enumerate}" then "" else "．"
    let toSuru := if hyp.endsWith "$" then " とする" else "とする"
    let sep := if c.startsWith "\\begin" then "\n" else ""
    return s!"{hyp}{toSuru}．このとき，{sep}{c}{stop}"

/-- 定義（集合の内包表記 `{π | …}` を値とするもの）を tex にする。 -/
def defTex (name : Name) (val : Expr) : M String := do
  lambdaTelescope val fun xs body => do
    let mut parts : Array String := #[]
    let mut args : Array String := #[]
    for x in xs do
      let d ← x.fvarId!.getDecl
      let t ← whnfR d.type
      if t.isSort then continue
      if let some c ← isClass? t then
        match t.getAppArgs.find? (·.isFVar) with
        | some (.fvar a) => parts := parts.push s!"${spaceName (← a.getDecl).userName}$ を{spaced (← spaceKind #[c])}"
        | _ => pure ()
        continue
      args := args.push (texName d.userName)
      match t.getAppFnArgs with
      | (``MeasureTheory.Measure, #[α, _]) => parts := parts.push s!"${texName d.userName}$ を ${← space α}$ 上の測度"
      | _ => parts := parts.push (← binderDesc x)
    let head := match name with
      | `Wasserstein.Couplings => s!"\\Couplings({",".intercalate args.toList})"
      | _ => name.toString
    match body.getAppFnArgs with
    | (``Set.ofPred, #[ty, p]) =>
      withLocalDeclD `π ty fun π => do
        return s!"{"，".intercalate parts.toList} とする．${head}$ を，次をみたす{← binderDesc π}の全体と定める．\n{← prop (mkApp p π).headBeta (top := true)}"
    | (c, a) => throwError "TexGen: 内包表記でない定義 {c} {a.size} {body.getAppFn.ctorName}"

/-- `#texgen name₁ name₂ …` で，各宣言の tex を JSON 行（`{"name", "tex"}`）で標準出力に出す。 -/
elab "#texgen " ids:ident+ : command => do
  for id in ids do
    let name ← liftCoreM <| realizeGlobalConstNoOverloadWithInfo id
    let ci ← getConstInfo name
    let out ← liftTermElabM do
      match ci with
      | .defnInfo v => (defTex name v.value).run' {}
      | _ => (theoremTex ci.type).run' {}
    IO.println (Json.mkObj [("name", Json.str name.toString), ("tex", Json.str out)]).compress

end TexGen
