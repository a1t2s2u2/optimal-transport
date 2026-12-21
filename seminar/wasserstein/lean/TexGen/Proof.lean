import TexGen.Render

/-!
# 証明の tex の生成

tex の証明は，Lean の証明の途中の主張（`have h : P`，`obtain ⟨x, h⟩`，`let U := …`）を
`% lean:begin 宣言名/h` … `% lean:end` の区間として並べ，その間に日本語で理由を書く。

証明項では `have` は非依存の `let` に，`let` は依存する `let` に，`obtain` と `intro` の仮定は `λ` の束縛になる。
区間の名前 `宣言名/h₁/h₂` は，証明の流れ（`have` の証明の中には入らない）で最初に見つかる `h₁`，
その証明の中の `h₂`，… を指す。
-/

open Lean Meta Elab Command

namespace TexGen

/-- 束縛名が tex の証明の段として名指しできるか（`this` と自動生成の名前は除く）。 -/
def stepName? (n : Name) : Bool :=
  !n.hasMacroScopes && !n.isInternal && n != `this && !n.isAnonymous && !(n.toString.startsWith "_")

/-- 見つかった段：束縛変数（局所変数）と，`let` なら値。 -/
structure Step where
  x : Expr
  val? : Option Expr

/-- 証明項 `e` の中で名前の列 `path` の段を探し，見つかれば局所文脈の中で `k` を呼ぶ。 -/
partial def findStepAux {α} (lamOk : Bool) (e : Expr) (path : List Name) (k : Step → M α) : M (Option α) := do
  match path with
  | [] => return none
  | p :: rest =>
    match e with
    | .letE n t v b _ =>
      if n == p then
        if rest.isEmpty then
          return some (← withLocalDeclD n t fun x => k { x, val? := some v })
        if let some r ← findStepAux lamOk v rest k then return some r
        return ← withLocalDeclD n t fun x => findStepAux lamOk (b.instantiate1 x) rest k
      -- 名指しされていない `have` の証明の中には入らない（入れ子の段は `h₁/h₂` と書く）
      withLocalDeclD n t fun x => findStepAux lamOk (b.instantiate1 x) path k
    | .lam n t b _ =>
      withLocalDeclD n t fun x => do
        if n == p && lamOk then
          if rest.isEmpty then return some (← k { x, val? := none })
          return ← findStepAux lamOk (b.instantiate1 x) rest k
        findStepAux lamOk (b.instantiate1 x) path k
    | .app f a =>
      if let some r ← findStepAux lamOk f path k then return some r
      findStepAux lamOk a path k
    | .mdata _ b => findStepAux lamOk b path k
    | .proj _ _ b => findStepAux lamOk b path k
    | _ => return none

/-- 段を探す。`let`・`have` を先に探し，なければ仮定（λ の束縛変数）を探す
（主張の `∃ f, …` の束縛変数を `let f` と取り違えない）。 -/
def findStep {α} (e : Expr) (path : List Name) (k : Step → M α) : M (Option α) := do
  if let some r ← findStepAux false e path k then return some r
  findStepAux true e path k

/-- 段の主張が数式だけ，または「…，$X$」と数式で終わるなら，その数式を別行立てにする
（証明の段を一つずつ段落にしたとき，文中の数式が左に寄って並ばないように）。 -/
def displayTail (c : String) : String :=
  let ps := c.splitOn "$"
  if ps.length < 3 || ps.getLast! != "" then c else
  let x := ps[ps.length - 2]!
  let pre := "$".intercalate (ps.take (ps.length - 2))
  if pre == "" || pre.endsWith "，" then s!"{pre}\n\\[\n  {x}\n\\]\nが成り立つ"
  -- 「$\nu$-a.e. $y$ に対して $X$」
  else if pre.endsWith "に対して " then s!"{dropR pre 1}\n\\[\n  {x}\n\\]\nが成り立つ"
  else c

/-- 集合の合併 `a ∪ b ∪ …` の項を左から並べる。 -/
partial def unionTerms (e : Expr) : Array Expr :=
  match e.getAppFnArgs with
  | (``Union.union, #[_, _, a, b]) => unionTerms a ++ unionTerms b
  -- `Set` の合併は束の上限 `Max.max` として現れる
  | (``Max.max, #[ty, _, a, b]) =>
    if ty.isAppOf ``Set then unionTerms a ++ unionTerms b else #[e]
  | _ => #[e]

/-- 段を tex にする。命題は主張の文，データの `let` は定義 `U_n := …`。 -/
def stepTex (s : Step) : M String := do
  let t ← inferType s.x
  if ← isProp t then
    let c := displayTail (← prop t (top := true))
    -- 別行立てで始まる文の先頭の改行は落とす（区間の中に空行を作らない）
    let c := if c.startsWith "\n" then (c.drop 1).toString else c
    return s!"{c}{finish c}"
  let some v := s.val? | fail "データの束縛は let でなければ定義として書けない"
  lambdaTelescope v fun xs body => do
    -- 最後の変数が直積で座標だけを通して使われるなら `(x,y)`，`(x,y,z)` と書く
    if let some z := xs.back? then
      let zty ← inferType z
      let st ← get
      let body' ← mkLambdaFVars #[z] body
      if let .lam _ _ bb _ := body' then
        if let some (r, st') ← withCoords zty bb (fun v _ bd => (show M String from do
            let head ← math (mkAppN s.x xs.pop)
            let dom ← xs.pop.mapM fun w => do return s!"{← math w}\\in {← space (← inferType w)}"
            let dom := dom.push s!"{v}\\in {← space zty}"
            return s!"\\[\n  {head}{v}:={← math bd}\\qquad({",".intercalate dom.toList})\n\\]\nと定める．").run st) then
          set st'; return r
    let head ← math (mkAppN s.x xs)
    let dom ← xs.mapM fun y => do
      return s!"{← math y}\\in {← space (← inferType y)}"
    let rng := if dom.isEmpty then "" else s!"\\qquad({",".intercalate dom.toList})"
    let m ← math body
    -- 長い合併は項ごとに改行する
    let ts := unionTerms body
    if ts.size ≥ 3 && m.length > 160 then
      let ms ← ts.mapM math
      let lines := "\\\\\n  &\\cup ".intercalate ms.toList
      return s!"\\[\n  \\begin\{aligned}{head}:={"{}"}&{lines}\\end\{aligned}{rng}\n\\]\nと定める．"
    return s!"\\[\n  {head}:={m}{rng}\n\\]\nと定める．"

/-- 証明の最上位の段（`have`・`let` の値の中に入らずにたどれるもの）の名前を，現れる順に並べる。 -/
partial def topSteps (e : Expr) : MetaM (Array Name) := do
  match e with
  | .letE n t v b _ =>
    let rest ← withLocalDeclD n t fun x => topSteps (b.instantiate1 x)
    let _ := v
    return (if stepName? n then #[n] else #[]) ++ rest
  | .lam n t b _ => withLocalDeclD n t fun x => topSteps (b.instantiate1 x)
  | .app f a => return (← topSteps f) ++ (← topSteps a)
  | .mdata _ b => topSteps b
  | _ => return #[]

def proofValue (decl : Name) : MetaM Expr := do
  match ← getConstInfo decl with
  | .thmInfo v => return v.value
  | .defnInfo v => return v.value
  | _ => throwError "TexGen: 証明をもたない宣言 {decl}"

/-- `宣言名/h₁/h₂` の段の tex。 -/
def pathStepTex (spec : String) : MetaM String := do
  let parts := spec.splitOn "/"
  let decl := parts.head!.toName
  let path := parts.tail.map (·.toName)
  let v ← proofValue decl
  match ← (findStep v path stepTex).run' {} with
  | some s => return s
  | none => throwError "TexGen: 証明の段 {spec} が見つからない"

/-- `#texstep "宣言名/h" …`：段の tex を JSON 行で出す。`#texsteps 宣言名 …`：最上位の段の名前を出す。 -/
elab "#texstep " ss:str+ : command => do
  for s in ss do
    let spec := s.getString
    let out ← liftTermElabM do
      try return Json.mkObj [("name", Json.str spec), ("tex", Json.str (← pathStepTex spec))]
      catch e => return Json.mkObj [("name", Json.str spec), ("error", Json.str (← e.toMessageData.toString))]
    IO.println out.compress

elab "#texsteps " ids:ident+ : command => do
  for id in ids do
    let name ← liftCoreM <| realizeGlobalConstNoOverloadWithInfo id
    let out ← liftTermElabM do
      let ns ← topSteps (← proofValue name)
      return Json.mkObj [("name", Json.str name.toString), ("steps", Json.arr (ns.map (Json.str ·.toString)))]
    IO.println out.compress

end TexGen
