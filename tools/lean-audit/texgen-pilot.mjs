#!/usr/bin/env node
// 試作：Lean の主張から tex の主張を生成し，日本語の層と合わせてブロックを組み立てる。
//
//   node tools/lean-audit/texgen-pilot.mjs seminar/wasserstein
//
// 出力
//   lean/TexGen/pilot/generated.tex     組み立てた tex（数学の層は Lean から生成，日本語の層は prose.mjs）
//   site/dist/lean-pilot.html           手書きの tex と並べた比較ページ（生成物）

import { readFileSync, readdirSync, writeFileSync, statSync, mkdirSync } from "node:fs";
import { join, resolve } from "node:path";
import { execFileSync } from "node:child_process";
import { pathToFileURL } from "node:url";
import { resolveMacros, macrosToJsLiteral } from "../site/lib/macros.mjs";

const seminar = resolve(process.argv[2] ?? ".");
const leanDir = join(seminar, "lean");
const prose = (await import(pathToFileURL(join(leanDir, "TexGen", "pilot", "prose.mjs")).href)).default;

// ---- Lean から数学の層を生成 ----
const runFile = join(leanDir, ".lake", "texgen_run.lean");
writeFileSync(runFile, `import Wasserstein\nimport TexGen\n#texgen ${prose.map((p) => p.decl).join(" ")}\n`);
const run = (args) => execFileSync("lake", args, { cwd: leanDir, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"], maxBuffer: 1 << 26 });
run(["build", "TexGen"]);
let out;
try {
  out = run(["env", "lean", runFile]);
} catch (e) {
  console.error((e.stdout ?? "") + (e.stderr ?? ""));
  process.exit(1);
}
const generated = new Map();
for (const line of out.split("\n")) if (line.startsWith("{")) { const r = JSON.parse(line); generated.set(r.name, r.tex); }

// ---- 日本語の層の検査：数学の主張を書かない ----
// 日本語の層の数式は命名（「π ∈ Π(μ,ν) を coupling という」）に限る。
//   1. 関係記号（=，≤，<，⊂ など）と別行立ての数式を書かない（\in だけは命名に使ってよい）
//   2. 数学の層に現れない記号（英字・ギリシャ文字・マクロ）を使わない
const errors = [];
const RELATIONS = /=|<|>|\\(?:leq?|geq?|neq|subset|supset|subseteq|supseteq|notin|to|mapsto|forall|exists)(?![a-zA-Z])/;
const IGNORED = new Set(["\\mathcal", "\\in", "\\d", "\\left", "\\right", "\\qquad"]);
const tokens = (m) => new Set((m.match(/\\[a-zA-Z]+|[a-zA-Z]/g) ?? []).filter((t) => !IGNORED.has(t)));
for (const p of prose) {
  const math = generated.get(p.decl) ?? "";
  const pieces = [...math.matchAll(/\$([^$]+)\$|\\\[([^]*?)\\\]/g)].map((m) => m[1] ?? m[2]);
  const mathTokens = new Set(pieces.flatMap((m) => [...tokens(m)]));
  for (const field of ["before", "after"]) {
    const text = p[field] ?? "";
    if (/\\\[/.test(text)) errors.push(`${p.label}.${field}: 別行立ての数式を書かない`);
    for (const [, m] of text.matchAll(/\$([^$]+)\$/g)) {
      if (RELATIONS.test(m)) errors.push(`${p.label}.${field}: $${m}$ は関係を述べている（数学の主張は Lean の層に置く）`);
      for (const t of tokens(m))
        if (!mathTokens.has(t)) errors.push(`${p.label}.${field}: $${m}$ の ${t} は数学の層に現れない`);
    }
  }
}
if (errors.length) {
  for (const e of errors) console.log(`[日本語の層] ${e}`);
  process.exit(1);
}

// ---- 日本語の層と組み立てる ----
const blocks = prose.map((p) => {
  const math = generated.get(p.decl);
  if (!math) throw new Error(`${p.decl} の生成結果がない`);
  const body = [p.before, math, p.after].filter(Boolean).join("\n");
  return { ...p, math, tex: `\\begin{${p.env}}{${p.title}}{${p.label.split(":")[1]}}\n${body}\n\\end{${p.env}}` };
});
writeFileSync(
  join(leanDir, "TexGen", "pilot", "generated.tex"),
  "% 自動生成（tools/lean-audit/texgen-pilot.mjs）。数学の層は Lean の主張から，日本語の層は prose.mjs から。\n\n" +
    blocks.map((b) => b.tex).join("\n\n") + "\n",
);

// ---- 手書きの tex を取り出す ----
const handwritten = new Map();
const walk = (dir) => {
  for (const name of readdirSync(dir)) {
    const p = join(dir, name);
    if (statSync(p).isDirectory()) walk(p);
    else if (name.endsWith(".tex")) {
      const src = readFileSync(p, "utf8");
      for (const b of blocks) {
        const key = b.label.split(":")[1];
        const start = src.search(new RegExp(`\\\\begin\\{${b.env}\\}\\{.*\\}\\{${key}\\}`));
        if (start < 0) continue;
        const end = src.indexOf(`\\end{${b.env}}`, start);
        handwritten.set(b.label, src.slice(start, end + `\\end{${b.env}}`.length));
      }
    }
  }
};
walk(join(seminar, "tex"));

// ---- 比較ページ（tex の限定的な HTML 化）----
const esc = (s) => s.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
function texToHtml(tex) {
  let body = tex.replace(/^\\begin\{\w+\}\{(.*)\}\{[^{}]*\}\n?/, "").replace(/\\end\{\w+\}\s*$/, "");
  body = esc(body)
    .replace(/\$([^$]+)\$/g, (_, m) => `\\(${m}\\)`)
    .replace(/\\textbf\{([^{}]*)\}/g, "<strong>$1</strong>")
    .replace(/~/g, " ")
    .replace(/\\begin\{enumerate\}/g, "<ol>")
    .replace(/\\end\{enumerate\}/g, "</ol>")
    .replace(/\\item\s*/g, "<li>")
    .replace(/\\label\{[^}]*\}/g, "");
  return body;
}
const titleHtml = (t) => esc(t).replace(/\$([^$]+)\$/g, (_, m) => `\\(${m}\\)`).replace(/~/g, " ");
const macros = resolveMacros(join(seminar, "tex", "preamble.tex"));
const sections = blocks.map((b) => `
<section>
  <h2>${titleHtml(b.title)} <code>${esc(b.label)}</code></h2>
  <div class="cols">
    <div class="col"><h3>Lean から生成（数学の層）＋ 日本語の層</h3>
      <div class="block gen">${texToHtml(b.tex)}</div>
      <details><summary>生成された tex</summary><pre>${esc(b.tex)}</pre></details>
    </div>
    <div class="col"><h3>現在の手書きの tex</h3>
      <div class="block">${texToHtml(handwritten.get(b.label) ?? "(見つからない)")}</div>
      <details><summary>tex のソース</summary><pre>${esc(handwritten.get(b.label) ?? "")}</pre></details>
    </div>
  </div>
</section>`).join("\n");
const html = `<!doctype html><html lang="ja"><head><meta charset="utf-8"><title>Lean からの tex 生成（試作）</title>
<script>window.MathJax={tex:{inlineMath:[["\\\\(","\\\\)"]],displayMath:[["\\\\[","\\\\]"]],macros:{
${macrosToJsLiteral(macros)}
}},svg:{fontCache:"global"}};</script>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>
<style>
body{font-family:"Noto Sans JP",system-ui,sans-serif;max-width:1300px;margin:24px auto;padding:0 20px;color:#20262d;background:#fbfaf7;line-height:1.8}
h1{font-size:22px} h2{font-size:17px;margin-top:40px} h2 code{font-size:12px;color:#66717d}
h3{font-size:13px;color:#66717d;margin:0 0 6px}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:20px}
.block{padding:14px 18px;border:1px solid #dfe3e6;border-left:4px solid #4f46a5;border-radius:8px;background:#fff;font-size:15px}
.gen{border-left-color:#397047}
pre{white-space:pre-wrap;font-size:12px;background:#f2f3f2;padding:10px;border-radius:6px}
summary{font-size:12px;color:#66717d;cursor:pointer;margin-top:6px}
</style></head><body>
<h1>Lean からの tex 生成（試作）</h1>
<p>左は Lean の主張から自動生成した数学の層に，<code>prose.mjs</code> の日本語（タイトルと前後の文）を付けたもの．右は現在の手書きの tex．</p>
${sections}
</body></html>`;
const dist = join(seminar, "site", "dist");
mkdirSync(dist, { recursive: true });
writeFileSync(join(dist, "lean-pilot.html"), html);
console.log(`生成した：${join(leanDir, "TexGen", "pilot", "generated.tex")}`);
console.log(`比較ページ：${join(dist, "lean-pilot.html")}`);
