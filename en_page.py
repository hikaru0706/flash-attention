"""Generates the native English interactive page at public/en/index.html for flash-attention."""
import json
import pathlib
import re

EN_TECH_LD = json.dumps({
    '@context': 'https://schema.org',
    '@type': 'TechArticle',
    'headline': 'FlashAttention 1, 2 & 3 Visualized | SRAM Tiling, Online Softmax & GPU Memory Calculator',
    'description': 'Interactive visual guide to FlashAttention-1 (NeurIPS 2022), FlashAttention-2 (ICLR 2024), and FlashAttention-3 (NeurIPS 2024): HBM-to-SRAM tiling animation, exact Online Softmax derivation, 4-element numerical proof, RTX 5070 to B200 Roofline calculator, and Triton kernel.',
    'url': 'https://researchnote.org/flash-attention/en/',
    'inLanguage': 'en',
    'datePublished': '2026-12-23',
    'dateModified': '2026-12-23',
    'author': {'@type': 'Person', 'name': 'Hikaru Miyashita', 'url': 'https://researchnote.org/about/'},
    'about': [
        {'@type': 'Thing', 'name': 'FlashAttention'},
        {'@type': 'Thing', 'name': 'GPU Architecture'},
        {'@type': 'Thing', 'name': 'Online Softmax'},
        {'@type': 'Thing', 'name': 'Transformer'},
    ],
}, ensure_ascii=False)

EN_FAQ_LD = json.dumps({
    '@context': 'https://schema.org',
    '@type': 'FAQPage',
    'mainEntity': [
        {
            '@type': 'Question',
            'name': 'Is FlashAttention an approximation or exact attention?',
            'acceptedAnswer': {
                '@type': 'Answer',
                'text': 'FlashAttention is 100% exact attention (up to floating-point rounding). Using Online Softmax with the rescaling factor exp(m_old - m_new), it incrementally corrects running maxima and normalization denominators block by block without ever materializing the N x N attention matrix in HBM.',
            },
        },
        {
            '@type': 'Question',
            'name': 'Why is FlashAttention faster even though it recomputes S and P during backpropagation?',
            'acceptedAnswer': {
                '@type': 'Answer',
                'text': 'Modern GPUs are heavily memory-bandwidth bound for standard attention. Recomputing small tiles inside fast on-chip SRAM (20-33 TB/s) avoids round-tripping O(N^2) matrices to slow HBM (1-3 TB/s), making total wall-clock time much faster despite extra FLOPs.',
            },
        },
        {
            '@type': 'Question',
            'name': 'What are the key differences between FlashAttention-1, 2, and 3?',
            'acceptedAnswer': {
                '@type': 'Answer',
                'text': 'FA-1 introduced IO-aware SRAM tiling, Online Softmax, and backward recomputation for O(N) memory. FA-2 swapped loop order (outer Q, inner K/V), parallelized across sequence length, split Q across warps, and cut non-matmul FLOPs for ~2x speedup. FA-3 exploited Hopper (H100) TMA/WGMMA producer-consumer asynchrony, GEMM/Softmax ping-pong overlap, and incoherent FP8 quantization to reach 75-85% of H100 peak FLOPs.',
            },
        },
    ],
}, ensure_ascii=False)


# 日本語版の JS の文を英語に置き換える（図の中の文字・ステップの表示・計算機の結論）
JS_EN = [
    ("標準 Attention は ${fmtBytes(stdMem)}、FlashAttention でも <strong>${fmtBytes(faMem)}</strong> が必要で、<strong>どちらもこの GPU 1 枚には載りません</strong>。",
     "Standard Attention needs ${fmtBytes(stdMem)} and FlashAttention still needs <strong>${fmtBytes(faMem)}</strong>, so <strong>neither fits on this single GPU</strong>."),
    ("（VRAM ${gpu.vram} GB, Ridge Point ≈ ${ridge.toFixed(0)} FLOP/B）</strong>：",
     " (VRAM ${gpu.vram} GB, Ridge Point ≈ ${ridge.toFixed(0)} FLOP/B)</strong>: "),
    ("1/4: S = QKᵀ を計算して HBM へ書き出し",
     "1/4: Compute S = QKᵀ, write it to HBM"),
    ("2/4: HBM から S を再読込 → Softmax → P を HBM へ書出",
     "2/4: Re-read S from HBM → Softmax → write P to HBM"),
    ("3/4: HBM から P, V を読み込み O = PV を計算",
     "3/4: Read P, V from HBM, compute O = PV"),
    ("4/4: 完了（学習時は逆伝播のため P を HBM に保持）",
     "4/4: Done (training keeps P in HBM for backward)"),
    ("全 N×N 行列",
     "Full N×N matrix"),
    ("書き出し発生！(N×N)",
     "Written! (N×N)"),
    ("書き出し発生！(2×N×N)",
     "Written! (2×N×N)"),
    ("HBM 圧迫中 (N×N)",
     "Occupying HBM (N×N)"),
    ("O(N²) メモリ消費！",
     "O(N²) memory used!"),
    ("合計 ~4N² 回の HBM 往復",
     "~4N² HBM transfers in total"),
    ("tile:'完了'",
     "tile:'Done'"),
    ("標準 Attention は N×N の巨大行列 S をそのまま遅い HBM へ書き出します。",
     "Standard Attention writes the huge N×N matrix S straight to slow HBM."),
    ("Softmax のためだけに巨大な S を HBM から読み直し、P をまた HBM へ書きます。",
     "It re-reads S from HBM just for the Softmax, then writes P back to HBM."),
    ("すでに HBM 帯域が飽和し、高速な Tensor Core はデータ待ちで遊んでいます。",
     "HBM bandwidth is saturated, so the fast Tensor Cores sit idle waiting for data."),
    ("シーケンス長 N が 2 倍になるとメモリも HBM 通信も 4 倍に爆発し、すぐ OOM します。",
     "Doubling the sequence length N quadruples both memory and HBM traffic, and it soon runs out of memory."),
    ("ステップ ${idx + 1} / ${GRID * GRID}（外ループ K_${j},V_${j} → 内ループ Q_${i}）",
     "Step ${idx + 1} / ${GRID * GRID} (outer K_${j},V_${j} → inner Q_${i})"),
    ("ステップ ${idx + 1} / ${GRID * GRID}（外ループ Q_${i} → 内ループ K_${j},V_${j}）",
     "Step ${idx + 1} / ${GRID * GRID} (outer Q_${i} → inner K_${j},V_${j})"),
    ("ゼロ！（SRAM 内で即時破棄）",
     "None (discarded inside SRAM)"),
    ("累積タイル転送 ${(idx + 1)} / 16（O_${i} は毎回 HBM 更新）",
     "Tile transfers ${(idx + 1)} / 16 (O_${i} updated in HBM every time)"),
    ("FA-1：K_${j}, V_${j} を SRAM に置き、Q_${i} を順に読み込みます。S_${i}${j} は SRAM 上で Online Softmax に吸収されて消えるため、HBM に N×N は一切書きません。ただし O_${i} の読み書きが外側ループ分だけ発生します。",
     "FA-1: keeps K_${j}, V_${j} in SRAM and loads Q_${i} in turn. S_${i}${j} is absorbed by Online Softmax inside SRAM, so nothing N×N is ever written to HBM. However, O_${i} is read and written once per outer-loop step."),
    ("Q_${i}, O_${i} は SRAM 常駐（最後に 1 回だけ HBM 書出）",
     "Q_${i}, O_${i} stay in SRAM (one HBM write at the end)"),
    ("FA-2：Q_${i} と未正規化出力 Õ_${i} を SRAM に常駐させ、K_${j}, V_${j} をストリーム読込。α = exp(m_old − m_new) で過去ブロックを厳密修正し、j=3 完了時だけ l_${i} で割って HBM へ書き出します！",
     "FA-2: keeps Q_${i} and the unnormalized output Õ_${i} in SRAM while streaming K_${j}, V_${j}. α = exp(m_old − m_new) corrects the earlier blocks exactly, and only after j=3 is the result divided by l_${i} and written to HBM."),
    ("HBM（大容量・低速：0.6〜3.3 TB/s）",
     "HBM (large, slow: 0.6–3.3 TB/s)"),
    ("On-Chip SRAM（極小・超高速：~20–33 TB/s）",
     "On-Chip SRAM (tiny, fast: ~20–33 TB/s)"),
    ("巨大 N²",
     "Huge N²"),
    ("小タイル",
     "Tiles"),
    ("HBM に実体化！",
     "Stored in HBM!"),
    ("O(N²) で OOM 原因",
     "O(N²) → OOM"),
    ("N × N 行列なし",
     "No N × N matrix"),
    ("HBM に保存するのは",
     "HBM keeps only"),
    ("O と L = m+log(l)",
     "O and L = m+log(l)"),
    ("のみ → O(N)",
     "→ O(N)"),
    ("計算進捗（概念上の (i, j) ブロック対応）",
     "Progress (conceptual (i, j) blocks)"),
    ("■ 黄 = 現在処理中",
     "■ Yellow = current"),
    ("■ 緑 = 計算完了",
     "■ Green = done"),
    ("※FA-2は行ごと独立並列",
     "FA-2: rows run in parallel"),
    ("※FA-1は列ごと外側ループ",
     "FA-1: outer loop over columns"),
    ("※標準は一括でHBM往復",
     "Standard: all via HBM"),
    ("標準 Attention の SRAM 使い方（非効率）",
     "How Standard Attention uses SRAM"),
    ("1. QKᵀ の一部を計算 → すぐ HBM へ書き戻す",
     "1. Compute part of QKᵀ → write back to HBM"),
    ("2. Softmax で HBM から再読込 → また HBM へ書戻",
     "2. Re-read for Softmax → write to HBM again"),
    ("3. Tensor Core は大半の時間メモリ待ち",
     "3. Tensor Cores mostly wait for memory"),
    ("SRAM常駐",
     "In SRAM"),
    ("都度読込",
     "Reloaded"),
    ("ストリーム",
     "Streamed"),
    ("SRAM 内 Fused 演算（タイル (${info.i}, ${info.j})）",
     "Fused ops inside SRAM (tile (${info.i}, ${info.j}))"),
    ("← 過去を修正",
     "← fix the past"),
    ("★ j=3 完了！ここで 1 回だけ O_${info.i} = Õ_${info.i} / l_${info.i} を HBM へ書出",
     "★ j=3 done: write O_${info.i} = Õ_${info.i} / l_${info.i} to HBM once"),
    ("※ Õ はまだ HBM に書かず SRAM 内に保持",
     "Õ stays in SRAM, not written to HBM yet"),
    ("※ FA-1: O_${info.i} を HBM へ中間更新（FA-2 で改善）",
     "FA-1: O_${info.i} updated in HBM each time (improved in FA-2)"),
]


def build_en(pub: pathlib.Path, ja_html: str) -> str:
    style_m = re.search(r'<style>(.*?)</style>', ja_html, re.S)
    script_m = re.search(r'<script>\s*\(function\(\)\{(.*?)\}\)\(\);\s*</script>', ja_html, re.S)
    assert style_m and script_m, 'Failed to extract style/script from flash-attention'
    css = style_m.group(1)
    js = script_m.group(1)
    for a, b in JS_EN:
        assert a in js, f'日本語版の文が変わっています: {a}'
        js = js.replace(a, b)
    js = (js
          .replace('⏸ 一時停止', '⏸ Pause')
          .replace('▶ 再生', '▶ Play')
          .replace('× 削減', '× smaller')
          .replace('  ✓ 余裕', '  ✓ Fits')
          .replace('標準 Attention は <strong>', 'Standard Attention <strong>OOMs at ')
          .replace(' で即 OOM</strong> しますが、FlashAttention なら <strong>', '</strong>, while FlashAttention needs only <strong>')
          .replace('</strong> で動作します。', '</strong>.')
          .replace('標準 Attention は ', 'Standard Attention uses ')
          .replace(' 消費しますが、FlashAttention は ', ', whereas FlashAttention uses only ')
          .replace(' で済みます。', '.')
          .replace(' 算術強度は ', ' Arithmetic intensity jumps from ')
          .replace(' へ跳ね上がり、', ', ')
          .replace('<strong>演算律速（Tensor Core フル稼働領域）へ到達</strong>します！', '<strong>reaching the compute-bound Tensor Core regime</strong>!')
          .replace('メモリ律速の負荷を大幅に軽減できます。', 'dramatically alleviating the HBM memory bottleneck.'))

    en_html = f'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FlashAttention 1, 2 &amp; 3 Visualized | SRAM Tiling &amp; Online Softmax Lab</title>
<meta name="description" content="Interactive FlashAttention 1/2/3 guide: HBM-to-SRAM tiling animation, exact Online Softmax derivation in KaTeX, 4-element worked proof, RTX 5070 to B200 memory &amp; HBM I/O calculator, and Triton kernel.">
<link rel="canonical" href="https://researchnote.org/flash-attention/en/">
<link rel="alternate" hreflang="ja" href="https://researchnote.org/flash-attention/">
<link rel="alternate" hreflang="en" href="https://researchnote.org/flash-attention/en/">
<link rel="alternate" hreflang="x-default" href="https://researchnote.org/flash-attention/">
<meta property="og:type" content="article">
<meta property="og:site_name" content="Research Note">
<meta property="og:title" content="FlashAttention 1, 2 &amp; 3 Visualized | SRAM Tiling &amp; Online Softmax Lab">
<meta property="og:description" content="How FlashAttention achieves exact O(N) memory attention without materializing N×N matrices in HBM — interactive animation, KaTeX proof, and GPU Roofline calculator.">
<meta property="og:url" content="https://researchnote.org/flash-attention/en/">
<meta property="og:image" content="https://researchnote.org/flash-attention/og.png">
<meta name="twitter:card" content="summary_large_image">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" crossorigin="anonymous">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js" crossorigin="anonymous"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js" crossorigin="anonymous" onload="renderMathInElement(document.body,{{delimiters:[{{left:'$$',right:'$$',display:true}},{{left:'\\\\(',right:'\\\\)',display:false}}],throwOnError:false}});"></script>
<script type="application/ld+json">{EN_TECH_LD}</script>
<script type="application/ld+json">{EN_FAQ_LD}</script>
<style>{css}</style>
</head>
<body>
<header class="hero">
  <div class="wrap">
    <p class="eyebrow">IO-AWARE GPU ALGORITHM &amp; TRANSFORMER ARCHITECTURE</p>
    <h1>FlashAttention 1, 2 &amp; 3 Visualized<br>SRAM Tiling &amp; Online Softmax Lab</h1>
    <p class="lead">FlashAttention is not an approximation. It computes <strong>exact attention</strong> while keeping all intermediate \(N\\times N\) scores inside fast on-chip SRAM — eliminating \(\Theta(N^2)\) HBM reads/writes via <strong>tiling + Online Softmax + backward recomputation</strong>.</p>
    <div class="pills">
      <span>Dao et al. NeurIPS 2022 (FA-1)</span>
      <span>Dao ICLR 2024 (FA-2)</span>
      <span>Shah et al. NeurIPS 2024 (FA-3)</span>
      <span>Exact Attention</span>
      <span>Memory O(N²) → O(N)</span>
    </div>
    <div class="hero-links">
      <a class="btn primary" href="#lab-anim">Run SRAM Tiling Animation ↓</a>
      <a class="btn" href="#lab-calc">GPU Memory &amp; I/O Calculator</a>
      <a class="btn" href="#math">Online Softmax Proof</a>
      <a class="btn" href="../">日本語版 →</a>
    </div>
  </div>
</header>

<main class="wrap">
<section id="lab-anim">
  <h2><span class="no">01</span>Interactive Lab 1: HBM ↔ SRAM Tiling Animation</h2>
  <p>Switch between <strong>Standard Attention</strong> (materializing giant \(N\\times N\) matrices in slow HBM), <strong>FlashAttention-1</strong> (outer loop over \(K, V\)), and <strong>FlashAttention-2</strong> (outer loop over \(Q\) — single write of \(O_i\)).</p>
  <div class="lab-shell">
    <div class="toolbar">
      <button type="button" class="btn sm" data-mode="standard">Standard Attention (O(N²) HBM)</button>
      <button type="button" class="btn sm" data-mode="fa1">FlashAttention-1 (Outer K,V)</button>
      <button type="button" class="btn sm on" data-mode="fa2">FlashAttention-2 (Outer Q)</button>
      <span style="flex:1"></span>
      <button type="button" class="btn sm" id="btnPlay">⏸ Pause</button>
      <button type="button" class="btn sm" id="btnStep">Step →</button>
      <button type="button" class="btn sm" id="btnResetAnim">Reset</button>
    </div>
    <div class="sim-canvas-wrap"><canvas id="cvAnim" width="960" height="410"></canvas></div>
    <div class="stats-row">
      <div class="stat"><span class="k">Step</span><span class="v" id="stStep">—</span></div>
      <div class="stat"><span class="k">Active Tile (i, j)</span><span class="v" id="stTile">—</span></div>
      <div class="stat"><span class="k">N×N HBM Materialization</span><span class="v" id="stMat">—</span></div>
      <div class="stat"><span class="k">Relative HBM I/O</span><span class="v" id="stIo">—</span></div>
    </div>
    <p class="note" id="stExplain" style="margin:10px 0 0">—</p>
  </div>
</section>

<section id="math">
  <h2><span class="no">02</span>Exact Online Softmax Derivation</h2>
  <div class="formula-card">
    <h3>Block-Wise Exact Rescaling (Core 4 Equations)</h3>
    $$m_{{ij}} = \\mathrm{{rowmax}}(S_{{ij}}), \\qquad m_i^{{\\text{{new}}}} = \\max\\!\\big(m_i^{{\\text{{old}}}},\\; m_{{ij}}\\big)$$
    $$\\tilde{{P}}_{{ij}} = \\exp\\!\\big(S_{{ij}} - m_i^{{\\text{{new}}}}\\big), \\qquad \\alpha = \\exp\\!\\big(m_i^{{\\text{{old}}}} - m_i^{{\\text{{new}}}}\\big)$$
    $$\\ell_i^{{\\text{{new}}}} = \\alpha\\,\\ell_i^{{\\text{{old}}}} + \\mathrm{{rowsum}}(\\tilde{{P}}_{{ij}})$$
    $$\\tilde{{O}}_i^{{\\text{{new}}}} = \\alpha\\,\\tilde{{O}}_i^{{\\text{{old}}}} + \\tilde{{P}}_{{ij}} V_j \\qquad \\xrightarrow{{\\text{{once after loop}}}} \\qquad O_i = \\mathrm{{diag}}(\\ell_i)^{{-1}}\\,\\tilde{{O}}_i$$
    <p class="note">Exact 4-element check: with \\(\\mathbf{{s}}=[1,3,2,4]\\) and \\(\\mathbf{{v}}=[10,20,30,40]\\) split into two tiles, Block 1 gives \\(m_1=3, \\ell_1=1.135335, \\tilde{{O}}_1=21.353353\\). Block 2 updates \\(m_2=4, \\alpha=e^{{-1}}, \\ell_2=1.553002, \\tilde{{O}}_2=51.915518 \\implies O = 51.915518 / 1.553002 = \\mathbf{{33.429142}}\\) — matching full Softmax to every digit.</p>
  </div>
</section>

<section id="lab-calc">
  <h2><span class="no">03</span>Interactive Lab 2: GPU Memory, HBM I/O &amp; Roofline Calculator</h2>
  <div class="lab-shell">
    <div class="calc-grid">
      <div>
        <div class="ctrl"><span class="lbl">GPU Target</span>
          <select id="gpuSel">
            <option value="rtx5070">RTX 5070 (12GB GDDR7, 672 GB/s)</option>
            <option value="rtx5090">RTX 5090 (32GB GDDR7, 1.8 TB/s)</option>
            <option value="a100">A100 80GB (HBM2e, 2.0 TB/s)</option>
            <option value="h100" selected>H100 SXM (80GB HBM3, 3.35 TB/s)</option>
            <option value="b200">B200 (192GB HBM3e, 8.0 TB/s)</option>
          </select>
        </div>
        <div class="ctrl"><span class="lbl">Seq Length N</span><input type="range" id="seqPow" min="9" max="16" step="1" value="13"><span class="val" id="vSeq">8,192</span></div>
        <div class="ctrl"><span class="lbl">Batch Size B</span><input type="range" id="batch" min="1" max="32" step="1" value="4"><span class="val" id="vBatch">4</span></div>
        <div class="ctrl"><span class="lbl">Heads H</span><input type="range" id="heads" min="4" max="64" step="4" value="32"><span class="val" id="vHeads">32</span></div>
        <div class="ctrl"><span class="lbl">Head Dim d</span><input type="range" id="hdim" min="64" max="256" step="64" value="128"><span class="val" id="vHdim">128</span></div>
        <div class="ctrl"><span class="lbl">Precision</span>
          <select id="dtype">
            <option value="2" selected>FP16 / BF16 (2 B)</option>
            <option value="1">FP8 (1 B — FA-3)</option>
            <option value="4">FP32 (4 B)</option>
          </select>
        </div>
      </div>
      <div>
        <div class="bar-wrap"><div class="bar-lbl"><span>Standard Attention Activation</span><span id="lblStdMem">—</span></div><div class="bar-track"><div class="bar-fill" id="barStd" style="background:#dc2626;width:80%"></div></div></div>
        <div class="bar-wrap"><div class="bar-lbl"><span>FlashAttention Activation</span><span id="lblFaMem">—</span></div><div class="bar-track"><div class="bar-fill" id="barFa" style="background:#059669;width:8%"></div></div></div>
        <div class="stats-row">
          <div class="stat"><span class="k">Memory Reduction</span><span class="v" id="cMemRatio">—</span></div>
          <div class="stat"><span class="k">HBM I/O Reduction</span><span class="v" id="cIoRatio">—</span></div>
          <div class="stat"><span class="k">Std Intensity</span><span class="v" id="cAiStd">—</span></div>
          <div class="stat"><span class="k">FA Intensity</span><span class="v" id="cAiFa">—</span></div>
        </div>
        <div class="tip-box" id="cVerdict" style="margin-top:12px">—</div>
      </div>
    </div>
  </div>
</section>

<section id="compare">
  <h2><span class="no">04</span>FlashAttention-1 vs 2 vs 3 Summary</h2>
  <table>
    <thead><tr><th>Version</th><th>Target GPU</th><th>Core Innovation</th><th>Peak Utilization</th></tr></thead>
    <tbody>
      <tr><td><strong>FA-1 (NeurIPS 2022)</strong></td><td>Ampere (A100)</td><td>SRAM tiling + Online Softmax + backward recomputation</td><td>~25–40%</td></tr>
      <tr><td><strong>FA-2 (ICLR 2024)</strong></td><td>Ampere / Ada / Hopper</td><td>Outer-Q loop, sequence-length parallelism, Split-Q warps, less non-matmul FLOPs</td><td>~50–73% (A100)</td></tr>
      <tr><td><strong>FA-3 (NeurIPS 2024)</strong></td><td>Hopper (H100)</td><td>TMA/WGMMA producer-consumer warp specialization, GEMM/Softmax overlap, Hadamard FP8</td><td>~75–85% (H100)</td></tr>
    </tbody>
  </table>
  <p class="note">This summary stops at version 3. FlashAttention-4, designed for Blackwell (B200), was published in March 2026 (<a href="https://arxiv.org/abs/2603.05451">arXiv:2603.05451</a>).</p>
</section>
</main>
<script>
(() => {{{js}}})();
</script>
<script async src="https://unei-dash.web.app/contact.js" data-site="flash-attention"></script>
<script async src="https://unei-dash.web.app/pv.js" data-site="flash-attention"></script>
</body>
</html>'''
    en_dir = pub / 'en'
    en_dir.mkdir(parents=True, exist_ok=True)
    (en_dir / 'index.html').write_text(en_html, encoding='utf-8')
    return en_html
