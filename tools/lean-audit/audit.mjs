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
// 6. tex の主張・証明と Lean の主張が，correspondence.lock.json に記録した対応から変わっていない
//    （片方だけ変わったら，対応を確認してから --accept で確定する）
//
// 検査の後，サイトに表示する Lean の主張を lean/statements.json に書き出す。
//
//   node tools/lean-audit/audit.mjs <dir> --accept <ラベル,…>   # 対応を確認したブロックの記録を更新
//   node tools/lean-audit/audit.mjs <dir> --accept-all          # すべて更新（初回のみ）
//
// 1 件でも違反があれば終了コード 1。

import { readFileSync, readdirSync, writeFileSync, statSync, existsSync, unlinkSync } from "node:fs";
import { join, resolve, relative } from "node:path";
import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import { pathToFileURL } from "node:url";
import { texgen } from "./texgen.mjs";

const argv = process.argv.slice(2);
const seminar = resolve(argv.find((a, i) => !a.startsWith("--") && argv[i - 1] !== "--accept") ?? ".");
const acceptAll = argv.includes("--accept-all");
const acceptIdx = argv.indexOf("--accept");
const accept = new Set(acceptIdx >= 0 ? (argv[acceptIdx + 1] ?? "").split(",").filter(Boolean) : []);
const leanDir = join(seminar, "lean");
// 検査に落ちた状態の主張を「Lean で検証済み」としてサイトに出さないよう，失敗時は書き出しを消す
const statementsPath = join(leanDir, "statements.json");
const failClosed = () => { if (existsSync(statementsPath)) unlinkSync(statementsPath); process.exit(1); };
const blueprint = (await import(pathToFileURL(join(leanDir, "blueprint.mjs")).href)).default;

const errors = [];
const err = (msg) => errors.push(msg);

// ---- 1. tex のラベル ----
const prefix = {
  definition: "def", lemma: "lem", theorem: "thm", proposition: "prop", corollary: "cor", remark: "rem",
};
const texLabels = new Map(); // label -> file
const texStatement = new Map(); // label -> 主張（環境の中身）
const texProof = new Map(); // label -> 証明（直後の proof 環境と，[…\ref{label}…の証明] の proof 環境）

// pos から始まる \begin{env} に対応する \end{env} の直後の位置（同名環境の入れ子を数える）
function endOf(src, env, pos) {
  const re = new RegExp(`\\\\(begin|end)\\{${env}\\}`, "g");
  re.lastIndex = pos;
  let depth = 0;
  for (const m of src.matchAll(re)) {
    if (m.index < pos) continue;
    depth += m[1] === "begin" ? 1 : -1;
    if (depth === 0) return m.index + m[0].length;
  }
  return src.length;
}
const proofs = []; // { opt, text, start }
function walk(dir) {
  for (const name of readdirSync(dir)) {
    const p = join(dir, name);
    if (statSync(p).isDirectory()) walk(p);
    else if (name.endsWith(".tex")) {
      const src = readFileSync(p, "utf8");
      const re = /\\begin\{(definition|lemma|theorem|proposition|corollary|remark)\}\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}\{([^{}]+)\}/g;
      for (const m of src.matchAll(re)) {
        const label = `${prefix[m[1]]}:${m[2]}`;
        texLabels.set(label, p);
        const end = endOf(src, m[1], m.index);
        texStatement.set(label, src.slice(m.index, end));
        // 直後（空白のみを挟む）の証明
        const after = src.slice(end);
        // 直後の証明でも，[定理~\ref{…}の証明] のように別のブロックを指すものは後で振り分ける
        const pm = /^\s*\\begin\{proof\}(?!\[[^\]]*\\ref\{)/.exec(after);
        if (pm) {
          const ps = end + pm[0].length - "\\begin{proof}".length;
          texProof.set(label, src.slice(ps, endOf(src, "proof", ps)));
        }
      }
      for (const m of src.matchAll(/\\begin\{proof\}\[([^\]]*\\ref\{[^\]]*)\]/g))
        proofs.push({ opt: m[1], text: src.slice(m.index, endOf(src, "proof", m.index)) });
    }
  }
}
for (const d of blueprint.tex) walk(join(leanDir, d));
// 離れた位置にある証明（\begin{proof}[定理~\ref{label}の…証明]）を対応するブロックに足す
for (const { opt, text } of proofs)
  for (const m of opt.matchAll(/\\ref\{([^{}]+)\}/g))
    if (texLabels.has(m[1])) texProof.set(m[1], (texProof.get(m[1]) ?? "") + "\n" + text);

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
  run(["build", "Wasserstein", "Audit", "TexGen"]);
} catch (e) {
  console.error((e.stdout ?? "") + (e.stderr ?? ""));
  console.error("lake build が失敗した");
  failClosed();
}

// ---- 4, 5. 公理と禁止パターン ----
const decls = (ks) => ks.flatMap((l) => entries[l].lean.map((n) => [l, n]));
const known = decls(kinds.known);
const checked = decls([...kinds.def, ...kinds.proof]);
const list = (xs) => "[" + xs.map(([, n]) => "`" + n).join(", ") + "]";
const forb = "[" + blueprint.forbidden.map((s) => JSON.stringify(s)).join(", ") + "]";
const auditFile = join(leanDir, ".lake", "audit_run.lean");
// 主張を短い名前で整形するため，形式化で使う名前空間を開いておく
writeFileSync(auditFile, `import Wasserstein\nimport Audit\nopen MeasureTheory Set Filter Topology Wasserstein\nopen scoped ENNReal NNReal\n#eval Audit.audit ${list(known)} ${list(checked)} ${forb}\n`);
let out;
try {
  out = run(["env", "lean", auditFile]);
} catch (e) {
  console.error((e.stdout ?? "") + (e.stderr ?? ""));
  failClosed();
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

// ---- 6. 対応の固定 ----
// 空白の違いは無視してハッシュを取る
const fp = (text) => text == null ? null :
  createHash("sha256").update(text.replace(/\s+/g, " ").trim()).digest("hex").slice(0, 16);
const lockPath = join(leanDir, "correspondence.lock.json");
const lock = existsSync(lockPath) ? JSON.parse(readFileSync(lockPath, "utf8")) : null;
if (!lock && !acceptAll) err(`[対応の固定] ${lockPath} がない。対応を確認したうえで --accept-all で作る`);
const current = {};
for (const label of [...texLabels.keys()].sort()) {
  const e = entries[label];
  if (!e) continue;
  const leanText = (e.lean ?? []).map((n) => {
    const r = results.get(n);
    return r && !r.missing ? `${n} : ${r.type} := ${r.value}` : `${n} : (なし)`;
  }).join("\n");
  current[label] = {
    kind: e.kind,
    tex: fp(texStatement.get(label)),
    // 注意（rem:）は証明を本文に含むので，主張のハッシュが証明も覆う
    ...(e.kind === "proof" ? { texProof: fp(texProof.get(label) ?? "") } : {}),
    ...(e.lean?.length ? { lean: fp(leanText) } : {}),
  };
}
for (const [label, cur] of Object.entries(current))
  if (cur.kind === "proof" && !texProof.get(label)) err(`[証明なし] ${label}: kind proof だが tex の証明が見つからない`);
const nextLock = {};
const what = { kind: "kind", tex: "tex の主張", texProof: "tex の証明", lean: "Lean の主張" };
for (const [label, cur] of Object.entries(current)) {
  const old = lock?.[label];
  if (acceptAll || accept.has(label) || !lock) { nextLock[label] = cur; continue; }
  if (!old) { err(`[要確認] ${label}: 新しいブロック。Lean との対応を確認して --accept ${label} で確定する`); continue; }
  const changed = Object.keys(what).filter((k) => old[k] !== cur[k]);
  if (changed.length) {
    err(`[要確認] ${label}: ${changed.map((k) => what[k]).join("，")}が変わった。` +
      `tex と Lean の対応（証明なら構成）を確認して --accept ${label} で確定する`);
    nextLock[label] = old;
  } else nextLock[label] = cur;
}
for (const label of accept) if (!(label in current)) err(`[--accept] ${label} というブロックはない`);
if (acceptAll || accept.size) {
  writeFileSync(lockPath, JSON.stringify(nextLock, null, 2) + "\n");
  console.log(`対応の記録を更新した：${acceptAll ? "すべて" : [...accept].join(", ")}`);
}

// ---- サイト用の Lean の主張 ----
const repoRoot = resolve(seminar, "..", "..");
const sourceOf = (r) => {
  const file = join(leanDir, ...r.module.split(".")) + ".lean";
  const lines = readFileSync(file, "utf8").split("\n").slice(r.line - 1, r.endLine);
  // docstring は除く（tex のラベルの記録なので，サイトには出さない）
  let text = lines.join("\n").replace(/^\s*\/--[^]*?-\/\s*/, "");
  // 定理は主張（`:=` の手前）まで，定義は本体まで（長いものは主張まで）
  const cut = text.search(/:=\s*by\b|:=\s*$|:=\s*\n|\swhere\s*$|\swhere\s*\n/m);
  if (r.value === "" || lines.length > 15) { if (cut >= 0) text = text.slice(0, cut).trimEnd(); }
  return { file: relative(repoRoot, file), line: r.line, source: text };
};
const statements = {};
for (const label of [...texLabels.keys()].sort()) {
  const e = entries[label];
  if (!e) continue;
  statements[label] = {
    kind: e.kind,
    ...(e.reason ? { reason: e.reason } : {}),
    ...(e.note ? { note: e.note } : {}),
    decls: (e.lean ?? []).flatMap((n) => {
      const r = results.get(n);
      return r && !r.missing ? [{ name: n, ...sourceOf(r), type: r.type }] : [];
    }),
  };
}
// 書き出しはすべての検査（texgen を含む）に通ってから行う（下の「報告」）

// ---- 7. Lean から生成した tex の主張（% lean:begin … % lean:end）と日本語の層 ----
const generated = texgen(seminar);
for (const e of generated.errors) err(e);

// ---- 報告 ----
console.log(`tex のブロック ${texLabels.size} 件：proof ${kinds.proof.length}，known ${kinds.known.length}，def ${kinds.def.length}，none ${kinds.none.length}`);
console.log(`未証明 ${unproved.length} 件，Lean から生成した主張 ${generated.count} 件`);
for (const e of errors) console.log(e);
if (errors.length) {
  console.log(`違反 ${errors.length} 件（statements.json を削除した。検査に通ると書き出す）`);
  failClosed();
}
writeFileSync(statementsPath, JSON.stringify(statements, null, 2) + "\n");
console.log("すべての検査に通った");
