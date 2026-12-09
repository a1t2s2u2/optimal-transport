# 最適輸送セミナー
#
# source of truth は各 seminar/*/tex/*.tex のみ。
# Web 版（site/）の md/html は生成物であり、編集も git 管理もしない。
#
# サイト生成のエンジンは tools/site/ にあり、全セミナーで共有する。
# セミナー固有の設定は seminar/<名前>/site.config.mjs に置く。

SITE := node tools/site
LINT := node tools/notation/lint.mjs

.PHONY: help sites cuturi-site wasserstein-site wasserstein-lint wasserstein-lean wasserstein-lean-accept wasserstein-texgen quantum-ot-site clean-sites ot-viz

help:
	@echo "make sites             すべてのセミナーのサイトを生成"
	@echo "make cuturi-site       計算最適輸送のサイトを生成"
	@echo "make wasserstein-site  Wasserstein 距離のサイトを生成"
	@echo "make wasserstein-lint  Wasserstein 距離の tex の記法と構成を検査"
	@echo "make wasserstein-lean  Wasserstein 距離の Lean 形式化と tex の対応を検査"
	@echo "make wasserstein-lean-accept LABELS=a,b  対応を確認したブロックの記録を更新"
	@echo "make wasserstein-texgen tex の % lean:begin … % lean:end を Lean の主張から再生成"
	@echo "make quantum-ot-site   量子最適輸送のサイトを生成"
	@echo "make clean-sites       生成したサイトを削除"
	@echo "make ot-viz            最適輸送 3D ビューアをローカルで開く"

sites: cuturi-site wasserstein-site quantum-ot-site

# --- Cuturi ---
cuturi-site:
	$(SITE)/tex2md.mjs seminar/cuturi --strict
	$(SITE)/build.mjs seminar/cuturi
	@echo "→ seminar/cuturi/site/dist/index.html をブラウザで開いてください"

# --- Wasserstein ---
wasserstein-site:
	$(SITE)/tex2md.mjs seminar/wasserstein --strict
	$(SITE)/build.mjs seminar/wasserstein
	@echo "→ seminar/wasserstein/site/dist/index.html をブラウザで開いてください"

wasserstein-lint:
	$(LINT) seminar/wasserstein

wasserstein-lean:
	node tools/lean-audit/audit.mjs seminar/wasserstein

# tex と Lean の対応を人が確認した後に，そのブロックの記録（lean/correspondence.lock.json）を更新する
wasserstein-lean-accept:
	@test -n "$(LABELS)" || (echo "LABELS=ラベル,… を指定する（例 LABELS=lem:wp-plans-tight）"; exit 2)
	node tools/lean-audit/audit.mjs seminar/wasserstein --accept $(LABELS)

# tex の生成部分（% lean:begin 名前 … % lean:end）を Lean の主張から書き直す
wasserstein-texgen:
	node tools/lean-audit/texgen.mjs seminar/wasserstein --write

# --- Quantum Optimal Transport ---
quantum-ot-site:
	$(SITE)/tex2md.mjs seminar/quantum-ot --strict
	$(SITE)/build.mjs seminar/quantum-ot
	@echo "→ seminar/quantum-ot/site/dist/index.html をブラウザで開いてください"

clean-sites:
	rm -rf seminar/*/site

# --- 最適輸送 3D ビューア ---
ot-viz:
	@echo "→ http://localhost:8765/ をブラウザで開いてください（Ctrl-C で終了）"
	python3 -m http.server 8765 -d tools/ot-viz
