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
partial def findStep {α} (e : Expr) (path : List Name) (k : Step → M α) : M (Option α) := do
  match path with
  | [] => return none
  | p :: rest =>
    match e with
    | .letE n t v b _ =>
      if n == p then
        if rest.isEmpty then
          return some (← withLocalDeclD n t fun x => k { x, val? := some v })
        if let some r ← findStep v rest k then return some r
        return ← withLocalDeclD n t fun x => findStep (b.instantiate1 x) rest k
      -- 名指しされていない `have` の証明の中には入らない（入れ子の段は `h₁/h₂` と書く）
      withLocalDeclD n t fun x => findStep (b.instantiate1 x) path k
    | .lam n t b _ =>
      withLocalDeclD n t fun x => do
        if n == p then
          if rest.isEmpty then return some (← k { x, val? := none })
          return ← findStep (b.instantiate1 x) rest k
        findStep (b.instantiate1 x) path k
    | .app f a =>
      if let some r ← findStep f path k then return some r
      findStep a path k
    | .mdata _ b => findStep b path k
    | .proj _ _ b => findStep b path k
    | _ => return none

/-- 段を tex にする。命題は主張の文，データの `let` は定義 `U_n := …`。 -/
def stepTex (s : Step) : M String := do
  let t ← inferType s.x
  if ← isProp t then
    let c ← prop t (top := true)
    -- 別行立てで始まる文の先頭の改行は落とす（区間の中に空行を作らない）
    let c := if c.startsWith "\n" then (c.drop 1).toString else c
    return s!"{c}{finish c}"
  let some v := s.val? | fail "データの束縛は let でなければ定義として書けない"
  lambdaTelescope v fun xs body => do
    -- 最後の変数が直積 `z : X × Y` で座標 `z.1`，`z.2` だけを通して使われるなら `(x,y)` と書く
    if let some z := xs.back? then
      if let (``Prod, #[α, β]) := (← whnfR (← inferType z)).getAppFnArgs then
        let r ← withLocalDeclD `x α fun x => withLocalDeclD `y β fun y => do
          let bd := body.replace fun t =>
            if t.isAppOfArity ``Prod.fst 3 && t.appArg! == z then some x
            else if t.isAppOfArity ``Prod.snd 3 && t.appArg! == z then some y else none
          if bd.containsFVar z.fvarId! then return none
          let pr ← mkAppM ``Prod.mk #[x, y]
          let head ← math (mkAppN s.x (xs.pop.push pr))
          let dom ← xs.pop.mapM fun w => do return s!"{← math w}\\in {← space (← inferType w)}"
          let dom := dom.push s!"(x,y)\\in {← space (← inferType z)}"
          return some s!"\\[\n  {head}:={← math bd}\\qquad({",".intercalate dom.toList})\n\\]\nと定める．"
        if let some r := r then return r
    let head ← math (mkAppN s.x xs)
    let dom ← xs.mapM fun y => do
      return s!"{← math y}\\in {← space (← inferType y)}"
    let rng := if dom.isEmpty then "" else s!"\\qquad({",".intercalate dom.toList})"
    return s!"\\[\n  {head}:={← math body}{rng}\n\\]\nと定める．"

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
