#!/usr/bin/env node
// tex の主張を Lean から生成する。
//
//   node tools/lean-audit/texgen.mjs <セミナーのディレクトリ> [--write]   # 例: make wasserstein-texgen
//
// tex のブロックの中に
//
//   % lean:begin Wasserstein.optimal_coupling_exists
//   （ここは Lean の主張から生成する。手で編集しない）
//   % lean:end
//
// と書くと，その区間を TexGen（lean/TexGen/Render.lean）が Lean の主張から生成した tex で置き換える。
// 区間の外（同じブロックの中）は日本語の層で，人が書く。日本語の層には数学の主張を書かない：
//   1. 数式に関係記号（=，≤，<，⊂ など）を書かない。`\in` と命名 `$S:=E$`（E は生成部分に現れる式）は書いてよい
//   2. 数式には，生成部分に現れる記号だけを使う（命名した記号を除く）
//   3. 別行立ての数式を書かない
// 生成部分のないブロックは日本語だけのブロック（記号の約束・文献の注意）とし，1 と 3 を課す。
// したがって数学の主張は，どのブロックでも Lean から生成した部分にしか現れない。
//
// 証明（proof 環境）には，Lean の証明の途中の主張を `% lean:begin 宣言名/h` … `% lean:end` の区間として置く
// （h は `have h`・`obtain ⟨…, h⟩`・`let h` の名前。入れ子は `宣言名/h₁/h₂`。TexGen/Proof.lean）。
// 証明の中の日本語の層にも 1–3 を課す（記号は証明の区間と主張のブロックの生成部分から）。
// 区間を置いた証明は，その宣言の最上位の段（`have`・`let`。名前が `this` のものを除く）をすべて，Lean と同じ順に置く。
//
// --write なしでは検査だけを行い，生成部分が古い・日本語の層が規則に反するとき違反を返す（audit.mjs から呼ぶ）。

import { readFileSync, readdirSync, writeFileSync, statSync } from "node:fs";
import { join, resolve, relative } from "node:path";
import { execFileSync } from "node:child_process";
import { pathToFileURL } from "node:url";

const REGION = /^([ \t]*)% lean:begin (\S+)[ \t]*\n([\s\S]*?)^[ \t]*% lean:end[ \t]*$/gm;
const BLOCK_ENVS = "definition|lemma|theorem|proposition|corollary|remark";

function texFiles(dir, out = []) {
  for (const name of readdirSync(dir)) {
    const p = join(dir, name);
    if (statSync(p).isDirectory()) texFiles(p, out);
    else if (name.endsWith(".tex")) out.push(p);
  }
  return out;
}

/** Lean で宣言の tex を生成する。name -> tex（失敗したものは error）。 */
function generate(leanDir, names, stepDecls = new Set()) {
  const runFile = join(leanDir, ".lake", "texgen_run.lean");
  const decls = [...names].filter((n) => !n.includes("/"));
  const steps = [...names].filter((n) => n.includes("/"));
  const cmds = [
    decls.length ? `#texgen ${decls.join(" ")}` : "",
    steps.length ? `#texstep ${steps.map((n) => JSON.stringify(n)).join(" ")}` : "",
    stepDecls.size ? `#texsteps ${[...stepDecls].join(" ")}` : "",
  ].filter(Boolean).join("\n");
  writeFileSync(runFile, `import Wasserstein\nimport TexGen\n${cmds}\n`);
  const out = execFileSync("lake", ["env", "lean", runFile], {
    cwd: leanDir, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"], maxBuffer: 1 << 26,
  });
  const res = new Map();
  for (const line of out.split("\n")) {
    if (!line.startsWith("{")) continue;
    const r = JSON.parse(line);
    res.set(r.steps ? `steps:${r.name}` : r.name, r);
  }
  return res;
}

const squash = (s) => s.replace(/\s+/g, "");
const IGNORED = new Set(["\\mathcal", "\\in", "\\d", "\\left", "\\right", "\\qquad", "\\,", "\\;"]);
const tokens = (m) => new Set((m.match(/\\[a-zA-Z]+|[a-zA-Z]/g) ?? []).filter((t) => !IGNORED.has(t)));
const RELATIONS = /=|<|>|\\(?:leq?|geq?|neq|subset|supset|notin|to|mapsto|forall|exists|iff|Rightarrow|weakto)(?![a-zA-Z])/;

/** 日本語の層（ブロックのうち生成部分以外）を検査する。 */
function checkProse(where, prose, generated) {
  const errs = [];
  const genSquashed = squash(generated);
  const pieces = [...generated.matchAll(/\$([^$]+)\$|\\\[([^]*?)\\\]/g)].map((m) => m[1] ?? m[2]);
  const allowed = new Set(pieces.flatMap((m) => [...tokens(m)]));
  if (/\\\[/.test(prose)) errs.push(`${where}: 日本語の層に別行立ての数式を書かない`);
  const maths = [...prose.matchAll(/\$([^$]+)\$/g)].map((m) => m[1]);
  // 命名 `$S:=E$`：E が生成部分に現れるなら，S の記号を使ってよい
  for (const m of maths) {
    const nm = /^(.+?):=(.+)$/s.exec(m);
    if (nm && genSquashed.includes(squash(nm[2]))) for (const t of tokens(nm[1])) allowed.add(t);
  }
  for (const m of maths) {
    const nm = /^(.+?):=(.+)$/s.exec(m);
    if (nm) {
      if (!genSquashed.includes(squash(nm[2]))) errs.push(`${where}: $${m}$ の右辺が生成部分に現れない（命名は生成部分の式にだけ付ける）`);
      continue;
    }
    if (RELATIONS.test(m)) errs.push(`${where}: $${m}$ は関係を述べている（数学の主張は Lean の層に置く）`);
    for (const t of tokens(m)) if (!allowed.has(t)) errs.push(`${where}: $${m}$ の ${t} は生成部分に現れない`);
  }
  return errs;
}

/** 生成部分のないブロック：関係記号と別行立ての数式を書かない。 */
function checkProseOnly(where, prose) {
  const errs = [];
  if (/\\\[/.test(prose)) errs.push(`${where}: 別行立ての数式がある（数学の主張は Lean から生成する）`);
  for (const m of prose.matchAll(/\$([^$]+)\$/g)) {
    if (/^(.+?):=(.+)$/s.test(m[1])) { errs.push(`${where}: $${m[1]}$ は定義を述べている（Lean から生成する）`); continue; }
    if (RELATIONS.test(m[1])) errs.push(`${where}: $${m[1]}$ は関係を述べている（数学の主張は Lean から生成する）`);
  }
  return errs;
}

/**
 * tex の生成部分を検査（write なら更新）する。違反の一覧を返す。
 * Lean のビルド（Wasserstein と TexGen）は済んでいること。
 */
export function texgen(seminar, { write = false } = {}) {
  const leanDir = join(seminar, "lean");
  const files = texFiles(join(seminar, "tex"));
  const regions = [];
  for (const f of files) {
    const src = readFileSync(f, "utf8");
    for (const m of src.matchAll(REGION)) regions.push({ file: f, indent: m[1], name: m[2], body: m[3], index: m.index, length: m[0].length });
  }
  if (!regions.length) return { errors: [], count: 0 };
  const stepDecls = new Set(regions.filter((r) => r.name.includes("/")).map((r) => r.name.split("/")[0]));
  const gen = generate(leanDir, new Set(regions.map((r) => r.name)), stepDecls);
  const errors = [];
  let unconverted = 0;
  const rel = (f) => relative(resolve(seminar, "..", ".."), f);

  for (const f of files) {
    let src = readFileSync(f, "utf8");
    const rs = regions.filter((r) => r.file === f);
    // 後ろから置き換える
    for (const r of [...rs].reverse()) {
      const g = gen.get(r.name);
      if (!g || g.error) { errors.push(`[生成] ${rel(f)}: ${r.name} を生成できない：${g?.error ?? "宣言がない"}`); continue; }
      const body = g.tex.split("\n").map((l) => (l ? r.indent + l : l)).join("\n") + "\n";
      if (squash(body) !== squash(r.body)) {
        if (write) src = src.slice(0, r.index) + `${r.indent}% lean:begin ${r.name}\n${body}${r.indent}% lean:end` + src.slice(r.index + r.length);
        else errors.push(`[生成] ${rel(f)}: ${r.name} の主張が Lean から生成したものと一致しない（make wasserstein-texgen で更新する）`);
      }
    }
    if (write) writeFileSync(f, src);

    // 日本語の層の検査：生成部分を含むブロックごとに
    const blockRe = new RegExp(`\\\\begin\\{(${BLOCK_ENVS})\\}\\{((?:[^{}]|\\{(?:[^{}]|\\{[^{}]*\\})*\\})*)\\}\\{([^{}]+)\\}([\\s\\S]*?)\\\\end\\{\\1\\}`, "g");
    const blocks = [...src.matchAll(blockRe)];
    for (const b of blocks) {
      const inner = b[4];
      const generatedParts = [...inner.matchAll(REGION)].map((m) => m[3]);
      if (!generatedParts.length) {
        errors.push(...checkProseOnly(`[日本語だけのブロック] ${rel(f)} ${b[3]}`, inner.replace(/%.*$/gm, "")));
        continue;
      }
      const prose = inner.replace(REGION, "").replace(/%.*$/gm, "");
      errors.push(...checkProse(`[日本語の層] ${rel(f)} ${b[3]}`, prose, generatedParts.join("\n")));
    }

    // 証明：直前のブロックの主張の生成部分とあわせて記号を検査し，最上位の段がそろっているかを見る
    for (const pf of src.matchAll(/\\begin\{proof\}(?:\[([^\]]*)\])?([\s\S]*?)\\end\{proof\}/g)) {
      const inner = pf[2];
      const stepRegions = [...inner.matchAll(REGION)];
      // 「定理~\ref{…}の証明」はその定理の証明，そうでなければ直前のブロックの証明
      const ref = pf[1]?.match(/\\ref\{[a-z]+:([^}]+)\}/)?.[1];
      const owner = (ref && blocks.find((b) => b[3] === ref)) || blocks.filter((b) => b.index < pf.index).at(-1);
      const label = owner ? owner[3] : "?";
      if (!stepRegions.length) {
        unconverted += 1;
        if (process.env.TEXGEN_LIST) console.log(`段のない証明：${rel(f)} ${label}`);
        continue;
      }
      const stmtParts = owner ? [...owner[4].matchAll(REGION)].map((m) => m[3]) : [];
      const prose = inner.replace(REGION, "").replace(/%.*$/gm, "");
      errors.push(...checkProse(`[証明の日本語の層] ${rel(f)} ${label}`, prose,
        [...stepRegions.map((m) => m[3]), ...stmtParts].join("\n")));
      // 宣言ごとに，最上位の段を Lean と同じ順にすべて置く
      const used = new Map();
      for (const m of stepRegions) {
        const [decl, top] = m[2].split("/");
        if (!top) continue;
        if (!used.has(decl)) used.set(decl, []);
        const arr = used.get(decl);
        if (arr.at(-1) !== top) arr.push(top);
      }
      for (const [decl, tops] of used) {
        const want = gen.get(`steps:${decl}`)?.steps ?? [];
        const missing = want.filter((w) => !tops.includes(w));
        if (missing.length) errors.push(`[証明の段] ${rel(f)} ${label}: ${decl} の段 ${missing.join("，")} が tex の証明にない`);
        const order = tops.filter((t) => want.includes(t));
        const expect = want.filter((w) => order.includes(w));
        if (order.join() !== expect.join()) errors.push(`[証明の段] ${rel(f)} ${label}: ${decl} の段の順序が Lean と違う（Lean：${expect.join("，")}）`);
      }
    }
  }
  return { errors, count: regions.length, unconverted };
}

// ---- CLI ----
if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const seminar = resolve(process.argv.slice(2).find((a) => !a.startsWith("--")) ?? ".");
  const write = process.argv.includes("--write");
  execFileSync("lake", ["build", "Wasserstein", "TexGen"], { cwd: join(seminar, "lean"), stdio: "ignore" });
  const { errors, count, unconverted } = texgen(seminar, { write });
  console.log(`生成部分 ${count} 件${write ? "を更新した" : "を検査した"}（段のない証明 ${unconverted} 件）`);
  for (const e of errors) console.log(e);
  if (unconverted) console.log(`段のない証明が ${unconverted} 件ある（TEXGEN_LIST=1 で一覧）。証明も Lean の段から生成する`);
  if (errors.length || unconverted) process.exit(1);
}
