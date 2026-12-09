import Lean

/-!
# 形式化の監査

`audit known proof forbidden` は，指定した宣言について次を JSON 行で出力する。

* `axioms`：依存する公理（`sorryAx` や独自の `axiom` を検出する）
* `forbidden`：本リポジトリの宣言を辿って直接使われている Mathlib の定数のうち，
  禁止パターンに当たるもの。`known`（tex で証明なしに認める定理の橋渡し）に指定した宣言の中身は辿らない。
* `type`，`value`：宣言の型（主張）と，定義なら本体を整形したもの（証明項は省略）。
  tex との対応の固定（`correspondence.lock.json`）に使う。
* `module`，`line`，`endLine`：宣言のあるモジュールと行（サイトにソースを表示するのに使う）。
-/

open Lean Elab Command

namespace Audit

/-- 定数の型と値に直接現れる定数。 -/
def directConsts (ci : ConstantInfo) : Array Name :=
  let v : Array Name := match ci with
    | .thmInfo v => v.value.getUsedConstants
    | .defnInfo v => v.value.getUsedConstants
    | .opaqueInfo v => v.value.getUsedConstants
    | _ => #[]
  ci.type.getUsedConstants ++ v

/-- 本リポジトリ（モジュール名が `Wasserstein` で始まる）の宣言か。 -/
def isOurs (env : Environment) (n : Name) : Bool :=
  match env.getModuleIdxFor? n with
  | some idx => (env.header.moduleNames[idx.toNat]!).getRoot == `Wasserstein
  | none => false

def jsonStrArr (xs : Array String) : String :=
  "[" ++ ", ".intercalate (xs.toList.map fun s => (Json.str s).compress) ++ "]"

/-- 式を整形する（証明項は `⋯` に省略し，幅を固定して改行位置を安定させる）。 -/
def ppStable (e : Expr) : CommandElabM String :=
  liftTermElabM <| withOptions (fun o => (o.setBool `pp.proofs false).set `format.width (100 : Nat)) do
    return toString (← Meta.ppExpr e)

def audit (known proof : List Name) (forbidden : List String) : CommandElabM Unit := do
  let env ← getEnv
  let knownSet : NameSet := known.foldl (·.insert ·) {}
  for root in known ++ proof do
    let some _ := env.find? root
      | IO.println s!"\{\"name\": {(Json.str root.toString).compress}, \"missing\": true}"
    let axs ← Lean.collectAxioms root
    -- 本リポジトリの宣言を辿り，外部定数を集める
    let mut visited : NameSet := {}
    let mut stack : Array Name := #[root]
    let mut external : NameSet := {}
    let isProof := proof.contains root
    while h : stack.size > 0 do
      let n := stack.back
      stack := stack.pop
      if visited.contains n then continue
      visited := visited.insert n
      let some ci := env.find? n | continue
      for c in directConsts ci do
        if isOurs env c then
          -- known に指定した宣言の中身は辿らない（root 自身は除く）
          if !(knownSet.contains c && c != root) then
            stack := stack.push c
        else
          external := external.insert c
    let bad := if isProof then
        external.toArray.filter fun c => forbidden.any fun pat => (c.toString.splitOn pat).length > 1
      else #[]
    let badStr := bad.map (·.toString) |>.qsort (· < ·)
    let doc := (← findDocString? env root).getD ""
    let some ci := env.find? root | continue
    let type ← ppStable ci.type
    let value ← match ci with
      | .defnInfo v => ppStable v.value
      | _ => pure ""
    let module := match env.getModuleIdxFor? root with
      | some idx => (env.header.moduleNames[idx.toNat]!).toString
      | none => ""
    let (line, endLine) := match ← findDeclarationRanges? root with
      | some r => (r.range.pos.line, r.range.endPos.line)
      | none => (0, 0)
    let j := Json.mkObj [
      ("name", Json.str root.toString), ("axioms", toJson (axs.map (·.toString))),
      ("forbidden", toJson badStr), ("doc", Json.str doc), ("type", Json.str type),
      ("value", Json.str value), ("module", Json.str module), ("line", toJson line),
      ("endLine", toJson endLine)]
    IO.println j.compress

end Audit
