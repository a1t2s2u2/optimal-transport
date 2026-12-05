# Lean からの tex 生成（試作）

```sh
node tools/lean-audit/texgen-pilot.mjs seminar/wasserstein
```

- `TexGen/Render.lean`：Lean の主張を tex の数式と日本語の定型句に変換する。対応表にない定数が現れると失敗する
- `prose.mjs`：日本語の層（タイトルと前後の文）。数式による主張は書かない
- `generated.tex`：組み立てた結果。比較ページは `site/dist/lean-pilot.html`（生成物）

対象は `def:wp-coupling`，`thm:wp-optimal-coupling-existence`，`thm:meas-disintegration` の 3 ブロック。
