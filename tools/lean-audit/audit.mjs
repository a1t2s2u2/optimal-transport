#!/usr/bin/env node
// tex と Lean 形式化の対応を検査する。
//
//   node tools/lean-audit/audit.mjs <セミナーのディレクトリ>   # 例: make wasserstein-lean
//
// 1. tex の定義・定理・補題・命題・系・注意のラベルが，すべて blueprint.mjs に載っている
// 2. blueprint.mjs の宣言が Lean に存在し，docstring に [tex: ラベル] を含む
// 3. lake build が通る
// 4. 宣言が標準の公理（propext, Classical.choice, Quot.sound）以外に依存しない（sorry・独自 axiom の禁止）
// 5. def / proof の宣言が，禁止パターンに当たる Mathlib の定数を直接使わない
//
// 1 件でも違反があれば終了コード 1。

import { readFileSync, readdirSync, writeFileSync, statSync } from "node:fs";
import { join, resolve } from "node:path";
import { execFileSync } from "node:child_process";
import { pathToFileURL } from "node:url";

const seminar = resolve(process.argv[2] ?? ".");
const leanDir = join(seminar, "lean");
const blueprint = (await import(pathToFileURL(join(leanDir, "blueprint.mjs")).href)).default;

const errors = [];
const err = (msg) => errors.push(msg);

// ---- 1. tex のラベル ----
const prefix = {
  definition: "def", lemma: "lem", theorem: "thm", proposition: "prop", corollary: "cor", remark: "rem",
};
const texLabels = new Map(); // label -> file
function walk(dir) {
  for (const name of readdirSync(dir)) {
    const p = join(dir, name);
    if (statSync(p).isDirectory()) walk(p);
    else if (name.endsWith(".tex")) {
      const src = readFileSync(p, "utf8");
      const re = /\\begin\{(definition|lemma|theorem|proposition|corollary|remark)\}\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}\{([^{}]+)\}/g;
      for (const m of src.matchAll(re)) texLabels.set(`${prefix[m[1]]}:${m[2]}`, p);
    }
  }
}
for (const d of blueprint.tex) walk(join(leanDir, d));

const entries = blueprint.entries;
for (const label of texLabels.keys())
  if (!(label in entries)) err(`[未対応] tex の ${label}（${texLabels.get(label)}）が blueprint.mjs にない`);
for (const label of Object.keys(entries))
  if (!texLabels.has(label)) err(`[古い対応] blueprint.mjs の ${label} が tex にない`);

const kinds = { def: [], proof: [], known: [], none: [] };
for (const [label, e] of Object.entries(entries)) {
  if (!(e.kind in kinds)) { err(`[kind] ${label}: 不明な kind ${e.kind}`); continue; }
  kinds[e.kind].push(label);
  if (e.kind === "none") { if (!e.reason) err(`[reason] ${label}: kind none には reason が必要`); continue; }
  if (!e.lean?.length) err(`[lean] ${label}: Lean の宣言がない`);
}

// ---- 独自 axiom の禁止（ソースの字句検査）----
function walkLean(dir, out = []) {
  for (const name of readdirSync(dir)) {
    const p = join(dir, name);
    if (statSync(p).isDirectory()) walkLean(p, out);
    else if (name.endsWith(".lean")) out.push(p);
  }
  return out;
}
for (const f of walkLean(join(leanDir, "Wasserstein"))) {
  readFileSync(f, "utf8").split("\n").forEach((line, i) => {
    if (/^\s*(private\s+)?axiom\s/.test(line)) err(`[axiom] ${f}:${i + 1}: 独自の axiom は置かない`);
  });
}

// ---- 3. ビルド ----
const run = (args) => execFileSync("lake", args, { cwd: leanDir, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"], maxBuffer: 1 << 28 });
try {
  run(["build", "Wasserstein", "Audit"]);
} catch (e) {
  console.error((e.stdout ?? "") + (e.stderr ?? ""));
  console.error("lake build が失敗した");
  process.exit(1);
}

// ---- 4, 5. 公理と禁止パターン ----
const decls = (ks) => ks.flatMap((l) => entries[l].lean.map((n) => [l, n]));
const known = decls(kinds.known);
const checked = decls([...kinds.def, ...kinds.proof]);
const list = (xs) => "[" + xs.map(([, n]) => "`" + n).join(", ") + "]";
const forb = "[" + blueprint.forbidden.map((s) => JSON.stringify(s)).join(", ") + "]";
const auditFile = join(leanDir, ".lake", "audit_run.lean");
writeFileSync(auditFile, `import Wasserstein\nimport Audit\n#eval Audit.audit ${list(known)} ${list(checked)} ${forb}\n`);
let out;
try {
  out = run(["env", "lean", auditFile]);
} catch (e) {
  console.error((e.stdout ?? "") + (e.stderr ?? ""));
  process.exit(1);
}
const results = new Map();
for (const line of out.split("\n")) if (line.startsWith("{")) { const r = JSON.parse(line); results.set(r.name, r); }

const standard = new Set(["propext", "Classical.choice", "Quot.sound"]);
const unproved = [];
for (const [label, name] of [...known, ...checked]) {
  const r = results.get(name);
  if (!r || r.missing) { err(`[宣言なし] ${label}: ${name} が Lean にない`); continue; }
  if (!r.doc.includes(`[tex: ${label}]`)) err(`[docstring] ${label}: ${name} の docstring に [tex: ${label}] がない`);
  const bad = r.axioms.filter((a) => !standard.has(a));
  if (bad.includes("sorryAx")) unproved.push(`${label} (${name})`);
  else if (bad.length) err(`[公理] ${label}: ${name} が ${bad.join(", ")} に依存する`);
  if (r.forbidden.length) err(`[禁止] ${label}: ${name} が ${r.forbidden.join(", ")} を直接使う`);
}
for (const u of unproved) err(`[未証明] ${u}`);

// ---- 報告 ----
console.log(`tex のブロック ${texLabels.size} 件：proof ${kinds.proof.length}，known ${kinds.known.length}，def ${kinds.def.length}，none ${kinds.none.length}`);
console.log(`未証明 ${unproved.length} 件`);
for (const e of errors) console.log(e);
if (errors.length) { console.log(`違反 ${errors.length} 件`); process.exit(1); }
console.log("すべての検査に通った");
