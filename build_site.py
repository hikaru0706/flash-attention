#!/usr/bin/env python3
"""Build script for FlashAttention 1/2/3 Interactive Tiled SRAM Lab (https://researchnote.org/flash-attention/)."""
import json
import pathlib
from PIL import Image, ImageDraw, ImageFont

ROOT = pathlib.Path(__file__).resolve().parent
PUB = ROOT / 'public'
PUB.mkdir(parents=True, exist_ok=True)


def make_og_image(path: pathlib.Path):
    w, h = 1200, 630
    img = Image.new('RGB', (w, h), (12, 17, 29))
    d = ImageDraw.Draw(img)

    for x in range(0, w, 60):
        d.line([(x, 0), (x, h)], fill=(23, 31, 50), width=1)
    for y in range(0, h, 60):
        d.line([(0, y), (w, y)], fill=(23, 31, 50), width=1)

    d.rectangle([0, 0, w, 10], fill=(37, 99, 235))

    font_paths = [
        '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
    ]
    font_big = font_med = font_sm = None
    for fp in font_paths:
        if pathlib.Path(fp).exists():
            font_big = ImageFont.truetype(fp, 52)
            font_med = ImageFont.truetype(fp, 28)
            font_sm = ImageFont.truetype(fp, 22)
            break
    if font_big is None:
        font_big = font_med = font_sm = ImageFont.load_default()

    d.text((64, 52), 'RESEARCHNOTE.ORG / FLASH-ATTENTION', fill=(96, 165, 250), font=font_sm)
    d.text((64, 102), 'FlashAttention 1 / 2 / 3', fill=(248, 250, 252), font=font_big)
    d.text((64, 168), 'SRAM Tiling & Online Softmax Lab', fill=(52, 211, 153), font=font_big)
    d.text((64, 246), 'IO-Aware Exact Attention: O(N^2) -> O(N) Memory  |  HBM <-> SRAM Animation', fill=(203, 213, 225), font=font_sm)

    # HBM box (left) and SRAM box (right)
    d.rounded_rectangle([64, 320, 520, 500], radius=16, fill=(30, 41, 59), outline=(248, 113, 113), width=3)
    d.text((88, 342), 'HBM (Large, Slow: 1-3 TB/s)', fill=(248, 113, 113), font=font_med)
    d.text((88, 392), 'Q, K, V, O  (No N x N S, P!)', fill=(226, 232, 240), font=font_sm)
    d.text((88, 434), 'FA-1 / FA-2 / FA-3: Tiled IO', fill=(148, 163, 184), font=font_sm)

    # Arrow
    d.line([(540, 410), (655, 410)], fill=(251, 191, 36), width=5)
    d.polygon([(665, 410), (645, 398), (645, 422)], fill=(251, 191, 36))
    d.text((555, 372), 'Tiles', fill=(251, 191, 36), font=font_sm)

    d.rounded_rectangle([680, 320, 1136, 500], radius=16, fill=(20, 40, 38), outline=(52, 211, 153), width=3)
    d.text((704, 342), 'On-Chip SRAM (19-33 TB/s)', fill=(52, 211, 153), font=font_med)
    d.text((704, 392), 'Qi, Kj, Vj -> Online Softmax', fill=(226, 232, 240), font=font_sm)
    d.text((704, 434), 'm_new, l_new, O_i  (Exact!)', fill=(148, 163, 184), font=font_sm)

    d.text((64, 548), 'Hikaru Miyashita  |  RTX 5070 / A100 / H100 / B200 Memory & IO Simulator', fill=(100, 116, 139), font=font_sm)
    img.save(path)


TECH_LD = json.dumps({
    '@context': 'https://schema.org',
    '@type': 'TechArticle',
    'headline': 'FlashAttention 1・2・3 完全図解｜SRAM タイリング・Online Softmax・GPU メモリ階層を数式とアニメーションで理解する',
    'description': 'Dao et al. (NeurIPS 2022), Dao (ICLR 2024), Shah et al. (NeurIPS 2024) の FlashAttention 1・2・3 を、HBM↔SRAM タイリングアニメーション、Online Softmax の KaTeX 厳密導出、4 要素手計算、RTX 5070〜B200 のメモリ・HBM I/O 計算機、Triton 疑似カーネルで完全解説。',
    'url': 'https://researchnote.org/flash-attention/',
    'inLanguage': 'ja',
    'datePublished': '2026-12-22',
    'dateModified': '2026-12-22',
    'author': {
        '@type': 'Person',
        'name': 'Hikaru Miyashita',
        'alternateName': '宮下 晃',
        'url': 'https://researchnote.org/about/',
    },
    'about': [
        {'@type': 'Thing', 'name': 'FlashAttention'},
        {'@type': 'Thing', 'name': 'GPU Architecture'},
        {'@type': 'Thing', 'name': 'Online Softmax'},
        {'@type': 'Thing', 'name': 'Transformer'},
    ],
}, ensure_ascii=False)

FAQ_LD = json.dumps({
    '@context': 'https://schema.org',
    '@type': 'FAQPage',
    'mainEntity': [
        {
            '@type': 'Question',
            'name': 'FlashAttention は近似アルゴリズムですか？それとも厳密に同じ出力になりますか？',
            'acceptedAnswer': {
                '@type': 'Answer',
                'text': '厳密（Exact）アルゴリズムです。浮動小数点の丸め誤差を除き、標準 Attention と数学的に完全に同一の出力を返します。鍵は Online Softmax の再スケーリング係数 exp(m_old - m_new) を使って、ブロック単位で最大値と正規化分母を逐次修正する点にあります。',
            },
        },
        {
            '@type': 'Question',
            'name': '逆伝播で N×N 行列を再計算するのに、なぜ標準 Attention より速いのですか？',
            'acceptedAnswer': {
                '@type': 'Answer',
                'text': '現代 GPU では演算（Tensor Core の FLOPs）が極端に速く、HBM の読み書き帯域がボトルネック（メモリ律速）だからです。標準 Attention のように N×N 行列を HBM へ書き戻して再読込するコストより、高速な SRAM 上で小さなタイルごとに S と P を再計算する方が HBM I/O が劇的に減り、結果として演算量は増えても実行時間は大幅に速くなります。',
            },
        },
        {
            '@type': 'Question',
            'name': 'FlashAttention-1、2、3 の一番の違いは何ですか？',
            'acceptedAnswer': {
                '@type': 'Answer',
                'text': 'FA-1 はタイリング＋Online Softmax＋逆伝播再計算で IO-Aware な O(N) メモリを実現しました。FA-2 はループ順を Q 外側へ入れ替えてシーケンス長並列化と Split-Q ワープ分割を行い、非行列積 FLOPs を削減して FA-1 比で約 2 倍高速化しました。FA-3 は Hopper (H100) 向けに TMA・WGMMA による Producer-Consumer 非同期実行、GEMM と Softmax の Ping-Pong 重ね合わせ、Hadamard 変換付き FP8 量子化を導入し H100 の理論性能 75〜85% に到達しました。',
            },
        },
    ],
}, ensure_ascii=False)

HTML_TEMPLATE = r'''<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FlashAttention 1・2・3 完全図解｜SRAM タイリング ＆ Online Softmax 実験室</title>
<meta name="description" content="FlashAttention-1/2/3（Dao et al. 2022–2024）を HBM↔SRAM タイリングアニメーション、Online Softmax の KaTeX 厳密導出、4 要素手計算、RTX 5070〜B200 のメモリ・HBM I/O 計算機、Triton カーネル解説で完全理解。">
<link rel="canonical" href="https://researchnote.org/flash-attention/">
<link rel="alternate" hreflang="ja" href="https://researchnote.org/flash-attention/">
<link rel="alternate" hreflang="en" href="https://researchnote.org/flash-attention/en/">
<link rel="alternate" hreflang="x-default" href="https://researchnote.org/flash-attention/">
<meta property="og:type" content="article">
<meta property="og:site_name" content="Research Note">
<meta property="og:title" content="FlashAttention 1・2・3 完全図解｜SRAM タイリング ＆ Online Softmax 実験室">
<meta property="og:description" content="なぜ N×N 行列を HBM に書かずに厳密 Attention が計算できるのか？アニメーション・KaTeX 導出・GPU メモリ＆I/O 計算機・FA1/2/3 比較表で徹底解説。">
<meta property="og:url" content="https://researchnote.org/flash-attention/">
<meta property="og:image" content="https://researchnote.org/flash-attention/og.png">
<meta name="twitter:card" content="summary_large_image">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" crossorigin="anonymous">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js" crossorigin="anonymous"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js" crossorigin="anonymous" onload="renderMathInElement(document.body,{delimiters:[{left:'$$',right:'$$',display:true},{left:'\\(',right:'\\)',display:false}],throwOnError:false});"></script>
<script type="application/ld+json">__TECH_LD__</script>
<script type="application/ld+json">__FAQ_LD__</script>
<style>
:root{
  color-scheme:light;
  --bg:#f4f5f7; --paper:#ffffff; --ink:#171c26; --sub:#525d70; --line:#d8dde6;
  --hero:#0c1220; --acc:#2563eb; --acc-soft:#e6effd; --green:#059669; --warm:#d97706; --red:#dc2626; --purple:#7c3aed;
}
@media (prefers-color-scheme:dark){
  :root{
    color-scheme:dark;
    --bg:#0e1118; --paper:#161b26; --ink:#e9edf5; --sub:#9aa4b8; --line:#293245;
    --hero:#080c16; --acc:#60a5fa; --acc-soft:#1a2944; --green:#34d399; --warm:#fbbf24; --red:#f87171; --purple:#a78bfa;
  }
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font-family:"Hiragino Sans","Noto Sans JP","Yu Gothic",system-ui,sans-serif;line-height:1.82;font-size:16px}
a{color:var(--acc)}
code,pre{font-family:"SFMono-Regular",Menlo,Consolas,monospace}
:not(pre)>code{background:var(--acc-soft);padding:1px 6px;border-radius:4px;font-size:.88em}
pre{background:#0d1322;color:#e2e8f0;padding:16px 18px;border-radius:10px;overflow-x:auto;font-size:13.2px;line-height:1.65;border:1px solid #1e293b}
.wrap{max-width:1040px;margin:0 auto;padding:0 20px}
header.hero{background:var(--hero);color:#f3f4f6;padding:46px 0 40px;border-bottom:4px solid var(--acc)}
.eyebrow{font-size:12.5px;letter-spacing:.11em;color:#60a5fa;margin:0 0 8px;text-transform:uppercase;font-weight:700}
.hero h1{font-size:clamp(24px,4.6vw,38px);line-height:1.3;margin:0 0 12px}
.hero .lead{font-size:15.5px;max-width:54em;margin:0 0 18px;color:#cbd5e1}
.pills{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 18px}
.pills span{font-size:12.5px;padding:3px 10px;border-radius:999px;background:#1e293b;border:1px solid #334155;color:#e2e8f0}
.hero-links{display:flex;flex-wrap:wrap;gap:10px}
.btn{display:inline-block;padding:8px 16px;border-radius:999px;font-size:13.5px;font-weight:700;text-decoration:none;border:1px solid #475569;color:#f3f4f6;cursor:pointer;background:transparent}
.btn.primary{background:var(--acc);border-color:var(--acc);color:#fff}
.btn.sm{padding:6px 12px;font-size:12.5px;color:var(--ink);border-color:var(--line);background:var(--paper)}
.btn.sm.on{background:var(--acc);border-color:var(--acc);color:#fff}
main{padding:16px 0 64px}
section{margin:48px 0}
h2{font-size:22px;line-height:1.4;margin:0 0 14px;padding-top:10px;border-top:3px solid var(--ink)}
h2 .no{color:var(--acc);margin-right:.4em}
h3{font-size:17.5px;margin:0 0 8px}
p{margin:0 0 .9em}
.card{background:var(--paper);border:1px solid var(--line);border-radius:12px;padding:18px 20px;margin:14px 0}
.lab-shell{background:var(--paper);border:1px solid var(--line);border-radius:14px;padding:18px;box-shadow:0 6px 24px rgba(15,23,42,.06)}
.toolbar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:12px;padding-bottom:12px;border-bottom:1px solid var(--line)}
.sim-canvas-wrap{border:1px solid var(--line);border-radius:10px;overflow:hidden;background:#0b101d}
.sim-canvas-wrap canvas{display:block;width:100%;height:auto}
@media (max-width:760px){.sim-canvas-wrap{overflow-x:auto}.sim-canvas-wrap canvas{min-width:840px}}
.stats-row{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin-top:12px}
.stat{background:var(--bg);border:1px solid var(--line);border-radius:9px;padding:10px 12px}
.stat .k{font-size:11.5px;color:var(--sub);display:block}
.stat .v{font-size:16.5px;font-weight:700;font-variant-numeric:tabular-nums}
.calc-grid{display:grid;grid-template-columns:1fr 1.15fr;gap:18px;align-items:start}
@media (max-width:820px){.calc-grid{grid-template-columns:1fr}}
.ctrl{display:flex;align-items:center;gap:10px;font-size:13.5px;margin:9px 0}
.ctrl span.lbl{min-width:128px;color:var(--sub)}
.ctrl input[type=range]{flex:1;accent-color:var(--acc)}
.ctrl select{flex:1;padding:6px 8px;border-radius:6px;border:1px solid var(--line);background:var(--paper);color:var(--ink);font-size:13.5px}
.ctrl .val{min-width:74px;text-align:right;font-weight:700;font-variant-numeric:tabular-nums}
.bar-wrap{margin:10px 0}
.bar-lbl{display:flex;justify-content:space-between;font-size:13px;margin-bottom:4px;font-weight:700}
.bar-track{height:22px;background:var(--bg);border:1px solid var(--line);border-radius:999px;overflow:hidden}
.bar-fill{height:100%;border-radius:999px;transition:width .25s}
.formula-card{background:var(--paper);border-left:4px solid var(--acc);border-top:1px solid var(--line);border-right:1px solid var(--line);border-bottom:1px solid var(--line);border-radius:0 10px 10px 0;padding:15px 18px;margin:14px 0;overflow-x:auto}
.tip-box{background:rgba(5,150,105,.08);border-left:4px solid var(--green);padding:13px 16px;border-radius:0 10px 10px 0;margin:14px 0}
.warn-box{background:rgba(220,38,38,.07);border-left:4px solid var(--red);padding:13px 16px;border-radius:0 10px 10px 0;margin:14px 0}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:14px}
.grid3{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px}
table{width:100%;border-collapse:collapse;font-size:13.8px;margin:12px 0;background:var(--paper)}
th,td{border:1px solid var(--line);padding:9px 11px;text-align:left;vertical-align:top}
th{background:var(--bg);font-weight:700}
details{background:var(--paper);border:1px solid var(--line);border-radius:10px;padding:12px 16px;margin:10px 0}
summary{font-weight:700;cursor:pointer}
.note{font-size:13.5px;color:var(--sub)}
/* スマホで横にはみ出さない */
.lab-grid>*,.calc-grid>*{min-width:0}.mathbox,.katex-display,.katex,table{position:relative}code{overflow-wrap:anywhere}pre code{overflow-wrap:normal}@media(max-width:640px){table{display:block;overflow-x:auto}.ctrl{flex-wrap:wrap}.ctrl select,.ctrl input[type=range]{min-width:0}}
</style>
</head>
<body>
<header class="hero">
  <div class="wrap">
    <p class="eyebrow">IO-AWARE GPU ALGORITHM &amp; TRANSFORMER ARCHITECTURE</p>
    <h1>FlashAttention 1・2・3 完全図解<br>SRAM タイリング ＆ Online Softmax 実験室</h1>
    <p class="lead">FlashAttention の本質は「近似で計算を減らすこと」ではありません。<strong>GPU の遅い HBM（メイン VRAM）へ \(N\times N\) 行列を一度も書き出さず、超高速なオンチップ SRAM の中でタイル単位の厳密な Online Softmax を完結させる</strong> IO-Aware 設計です。アニメーション・KaTeX 厳密導出・4 要素手計算・RTX 5070〜B200 実測見積もりまで 1 ページで完全解剖します。</p>
    <div class="pills">
      <span>Dao et al. NeurIPS 2022 (FA-1)</span>
      <span>Dao ICLR 2024 (FA-2)</span>
      <span>Shah et al. NeurIPS 2024 (FA-3)</span>
      <span>Exact（近似ゼロ）</span>
      <span>メモリ O(N²) → O(N)</span>
    </div>
    <div class="hero-links">
      <a class="btn primary" href="#lab-anim">SRAM タイリングを動かす ↓</a>
      <a class="btn" href="#lab-calc">GPU メモリ＆I/O 計算機</a>
      <a class="btn" href="#math">Online Softmax 導出</a>
      <a class="btn" href="#compare">FA-1 / 2 / 3 比較表</a>
      <a class="btn" href="https://researchnote.org/gpu/">関連：RTX 5070 GPU 解剖ノート →</a>
      <a class="btn" href="en/">English Version →</a>
    </div>
  </div>
</header>

<main class="wrap">

<section id="why">
  <h2><span class="no">01</span>1分で掴む核心：なぜ標準 Attention は遅くてすぐ OOM するのか？</h2>
  <div class="grid2">
    <div class="card">
      <h3>GPU のメモリ階層は「10 倍以上」の速度差がある</h3>
      <p>たとえば NVIDIA H100 の演算能力（FP16 Tensor Core）は <strong>989 TFLOPS</strong> ですが、メイン VRAM である <strong>HBM3 の帯域は 3.35 TB/s</strong> しかありません。一方、各 SM 内部にあるオンチップ <strong>SRAM（Shared Memory）は約 20〜33 TB/s</strong> と約 10 倍高速ですが、容量は SM あたり約 228 KB（GPU 全体でも約 30〜50 MB）しかありません。</p>
      <p class="note">RTX 5070（Blackwell）でも構造は同じ：GDDR7 帯域（672 GB/s）に対してオンチップ SRAM は桁違いに速いため、<strong>「HBM と何回往復したか」</strong>が実行時間のほぼすべてを決めます。</p>
    </div>
    <div class="card">
      <h3>標準 Attention は \(N\times N\) 行列を HBM へ 4 回も往復させる</h3>
      <ol style="margin:0;padding-left:1.3em">
        <li>HBM から \(Q, K\) を読み、\(S = QK^\top/\sqrt{d}\)（サイズ \(N\times N\)）を <strong>HBM へ書く</strong></li>
        <li>HBM から \(S\) を読み込み、\(P = \mathrm{softmax}(S)\)（サイズ \(N\times N\)）を <strong>HBM へ書く</strong></li>
        <li>（学習時）Dropout マスクや \(P\) をさらに <strong>HBM へ読み書き</strong></li>
        <li>HBM から \(P, V\) を読み込み、\(O = PV\) を計算して <strong>HBM へ書く</strong></li>
      </ol>
      <p style="margin-top:8px">結果、メモリも HBM 通信量も <strong>\(\Theta(N^2)\)</strong> で爆発します。</p>
    </div>
  </div>
</section>

<section id="lab-anim">
  <h2><span class="no">02</span>インタラクティブ Lab 1：HBM ↔ SRAM タイリング ＆ Online Softmax アニメーション</h2>
  <p>モードを切り替えて「再生」または「1 ステップ進む」を押してみてください。<strong>標準 Attention</strong> では中央に巨大な \(N\times N\) 行列 \(S, P\) が HBM 上で真っ赤に生成されるのに対し、<strong>FlashAttention-1 / 2</strong> では小さなタイルだけが SRAM へ運ばれ、HBM 上に \(N\times N\) 行列が一切作られないことが一目で分かります。</p>

  <div class="lab-shell">
    <div class="toolbar">
      <button type="button" class="btn sm" data-mode="standard">標準 Attention（HBM 往復地獄）</button>
      <button type="button" class="btn sm" data-mode="fa1">FlashAttention-1（外ループ K,V）</button>
      <button type="button" class="btn sm on" data-mode="fa2">FlashAttention-2（外ループ Q・推奨）</button>
      <span style="flex:1"></span>
      <button type="button" class="btn sm" id="btnPlay">⏸ 一時停止</button>
      <button type="button" class="btn sm" id="btnStep">1 ステップ進む →</button>
      <button type="button" class="btn sm" id="btnResetAnim">最初から</button>
    </div>

    <div class="sim-canvas-wrap">
      <canvas id="cvAnim" width="960" height="410"></canvas>
    </div>

    <div class="stats-row">
      <div class="stat"><span class="k">現在のステップ</span><span class="v" id="stStep">—</span></div>
      <div class="stat"><span class="k">処理中タイル (i, j)</span><span class="v" id="stTile">—</span></div>
      <div class="stat"><span class="k">HBM への N×N 書き出し</span><span class="v" id="stMat">—</span></div>
      <div class="stat"><span class="k">相対 HBM 読み書き回数</span><span class="v" id="stIo">—</span></div>
    </div>
    <p class="note" id="stExplain" style="margin:10px 0 0">—</p>
  </div>
</section>

<section id="math">
  <h2><span class="no">03</span>なぜ「タイル分割」しても厳密一致するのか？ Online Softmax の完全導出</h2>

  <div class="formula-card">
    <h3>Step 1：通常の Safe Softmax（3 パス必要）</h3>
    <p>ベクトル \(\mathbf{x} = (x_1, \dots, x_N)\) に対してオーバーフローを防ぐ Safe Softmax は、全要素を見て最大値 \(m\) と分母 \(\ell\) を確定する必要があります。</p>
    $$m = \max_{k=1\dots N} x_k, \qquad \ell = \sum_{k=1}^{N} e^{x_k - m}, \qquad \mathrm{softmax}(x_k) = \frac{e^{x_k - m}}{\ell}$$
  </div>

  <div class="formula-card">
    <h3>Step 2：ブロック単位の Online Softmax（FlashAttention の核心 4 式）</h3>
    <p>\(Q\) のブロック \(Q_i \in \mathbb{R}^{B_r \times d}\) に対し、\(K_j, V_j \in \mathbb{R}^{B_c \times d}\) が 1 ブロックずつ SRAM へ届くとします。直前までの走行最大値 \(m_i^{\text{old}}\)・走行分母 \(\ell_i^{\text{old}}\)・未正規化出力 \(\tilde{O}_i^{\text{old}}\) があるとき、新しいブロック \(S_{ij} = Q_i K_j^\top / \sqrt{d}\) が到着したら次の 4 本で<strong>厳密に修正</strong>できます。</p>
    $$m_{ij} = \mathrm{rowmax}(S_{ij}), \qquad m_i^{\text{new}} = \max\!\big(m_i^{\text{old}},\; m_{ij}\big)$$
    $$\tilde{P}_{ij} = \exp\!\big(S_{ij} - m_i^{\text{new}}\big), \qquad \alpha = \exp\!\big(m_i^{\text{old}} - m_i^{\text{new}}\big)$$
    $$\ell_i^{\text{new}} = \alpha\,\ell_i^{\text{old}} + \mathrm{rowsum}(\tilde{P}_{ij})$$
    $$\tilde{O}_i^{\text{new}} = \alpha\,\tilde{O}_i^{\text{old}} + \tilde{P}_{ij} V_j \qquad \xrightarrow{\text{全 } j \text{ 終了後に 1 回だけ}} \qquad O_i = \mathrm{diag}(\ell_i)^{-1}\,\tilde{O}_i$$
    <p class="note">※ \(\alpha = e^{m_i^{\text{old}} - m_i^{\text{new}}} \le 1\) を掛けることで、過去ブロックの指数基準を \(m_i^{\text{old}}\) から \(m_i^{\text{new}}\) へ遡及的に揃えています。しかも FlashAttention-2 では \(\ell_i^{-1}\) の除算をループ外の最後に 1 回だけ行うことで、非 Matmul FLOPs を大幅に削減しています。</p>
  </div>

  <div class="tip-box">
    <h3>4 要素ミニ手計算で「厳密一致」を確かめる</h3>
    <p>スコア \(\mathbf{s} = [1.0,\; 3.0,\; 2.0,\; 4.0]\)、値 \(\mathbf{v} = [10,\; 20,\; 30,\; 40]\) を 2 ブロック（前半 \([1,3]\)・後半 \([2,4]\)）に分けて計算します。</p>
    <table>
      <thead><tr><th>ステップ</th><th>最大値 \(m\)</th><th>補正係数 \(\alpha\)</th><th>分母 \(\ell\)</th><th>分子 \(\tilde{O}\)</th></tr></thead>
      <tbody>
        <tr>
          <td><strong>Block 1</strong>：\([1, 3]\)</td>
          <td>\(m_1 = 3.0\)</td>
          <td>—</td>
          <td>\(\ell_1 = e^{-2} + e^{0} \approx 1.135335\)</td>
          <td>\(\tilde{O}_1 = 10 e^{-2} + 20 e^{0} \approx 21.353353\)</td>
        </tr>
        <tr>
          <td><strong>Block 2</strong>：\([2, 4]\)</td>
          <td>\(m_2 = \max(3, 4) = 4.0\)</td>
          <td>\(\alpha = e^{3-4} = e^{-1} \approx 0.367879\)</td>
          <td>\(\ell_2 = e^{-1}\ell_1 + (e^{-2}+e^0) \approx 1.553002\)</td>
          <td>\(\tilde{O}_2 = e^{-1}\tilde{O}_1 + (30 e^{-2}+40 e^0) \approx 51.915518\)</td>
        </tr>
        <tr>
          <td><strong>最終出力 \(O = \tilde{O}_2 / \ell_2\)</strong></td>
          <td colspan="4"><strong>\(51.915518 / 1.553002 = 33.429142\)</strong> ← 全 4 要素を一括 Softmax した結果 \(33.429142\) と<strong>小数第 6 位まで完全一致！</strong></td>
        </tr>
      </tbody>
    </table>
  </div>

  <div class="formula-card">
    <h3>HBM I/O 計算量：なぜ「逆伝播で再計算」した方が速いのか？</h3>
    <p>SRAM 容量 \(M\)、ヘッド次元 \(d\) に対してタイル幅を \(B_c = \lceil \frac{M}{4d}\rceil, B_r = \min(\lceil \frac{M}{4d}\rceil, d)\) に選ぶと、FlashAttention の HBM アクセス量は次の通り厳密に評価されます（Dao et al., Theorem 2）。</p>
    $$\text{Standard Attention: } \Theta(Nd + N^2) \qquad \text{vs.} \qquad \text{FlashAttention: } \Theta\!\left(\frac{N^2 d^2}{M}\right)$$
    <p>典型的な \(d=64, M=192\text{ KB}\)（FP16 で約 \(98{,}304\) 要素）では \(d^2 / M \approx 4096 / 98304 \approx 1/24\) となり、<strong>HBM 読み書きが 1 桁近く減少</strong>します。さらに逆伝播（Backward）では巨大な \(S, P \in \mathbb{R}^{N\times N}\) を保存せず、保存しておいた \(O\) と対数正規化定数 \(L_i = m_i + \log \ell_i\)（サイズ \(O(N)\) のみ！）だけを使って SRAM 内で \(S_{ij}, P_{ij}\) を再計算します。FLOPs は多少増えても、圧倒的に遅い HBM 読み書きが激減するため<strong>学習全体で 2〜4 倍高速</strong>になります。</p>
  </div>
</section>

<section id="lab-calc">
  <h2><span class="no">04</span>インタラクティブ Lab 2：GPU メモリ爆発 ＆ HBM I/O 削減シミュレータ</h2>
  <p>シーケンス長 \(N\) や GPU（RTX 5070 12GB〜B200 192GB）を動かして、標準 Attention がどこで OOM（メモリ不足）になるか、FlashAttention で HBM 転送量と Roofline 算術強度がどれだけ改善するかを実測計算できます。</p>

  <div class="lab-shell">
    <div class="calc-grid">
      <div>
        <div class="ctrl">
          <span class="lbl">GPU プリセット</span>
          <select id="gpuSel">
            <option value="rtx5070" selected>RTX 5070 (12 GB GDDR7, 672 GB/s, 128 KB SRAM/SM)</option>
            <option value="rtx5090">RTX 5090 (32 GB GDDR7, 1792 GB/s, 128 KB SRAM/SM)</option>
            <option value="a100">A100 80GB (80 GB HBM2e, 2039 GB/s, 192 KB SRAM/SM)</option>
            <option value="h100">H100 80GB (80 GB HBM3, 3350 GB/s, 228 KB SRAM/SM)</option>
            <option value="b200">B200 192GB (192 GB HBM3e, 8000 GB/s, 228 KB SRAM/SM)</option>
          </select>
        </div>
        <div class="ctrl"><span class="lbl">シーケンス長 N</span><input type="range" id="seqPow" min="9" max="17" step="1" value="13"><span class="val" id="vSeq">8,192</span></div>
        <div class="ctrl"><span class="lbl">バッチサイズ B</span><input type="range" id="batch" min="1" max="16" step="1" value="4"><span class="val" id="vBatch">4</span></div>
        <div class="ctrl"><span class="lbl">Attention ヘッド数 H</span><input type="range" id="heads" min="4" max="64" step="4" value="32"><span class="val" id="vHeads">32</span></div>
        <div class="ctrl"><span class="lbl">ヘッド次元 d</span>
          <select id="hdim">
            <option value="64">64</option>
            <option value="128" selected>128（Llama-3 / DeepSeek 等の標準）</option>
          </select>
        </div>
        <div class="ctrl"><span class="lbl">精度 (dtype)</span>
          <select id="dtype">
            <option value="2" selected>BF16 / FP16（2 Bytes）</option>
            <option value="1">FP8（1 Byte・FA-3）</option>
          </select>
        </div>
      </div>

      <div>
        <div class="bar-wrap">
          <div class="bar-lbl"><span>標準 Attention ピーク活性化メモリ（S + P + Dropout）</span><span id="lblStdMem">—</span></div>
          <div class="bar-track"><div class="bar-fill" id="barStd" style="background:var(--red);width:50%"></div></div>
        </div>
        <div class="bar-wrap">
          <div class="bar-lbl"><span>FlashAttention ピークメモリ（Q,K,V,O + logsumexp L のみ）</span><span id="lblFaMem">—</span></div>
          <div class="bar-track"><div class="bar-fill" id="barFa" style="background:var(--green);width:5%"></div></div>
        </div>

        <div class="stats-row" style="margin-top:14px">
          <div class="stat"><span class="k">メモリ削減倍率</span><span class="v" id="cMemRatio">—</span></div>
          <div class="stat"><span class="k">HBM I/O 削減倍率（理論）</span><span class="v" id="cIoRatio">—</span></div>
          <div class="stat"><span class="k">標準 Attention 算術強度</span><span class="v" id="cAiStd">—</span></div>
          <div class="stat"><span class="k">FlashAttention 算術強度</span><span class="v" id="cAiFa">—</span></div>
        </div>
        <p class="note" id="cVerdict" style="margin:10px 0 0">—</p>
      </div>
    </div>
  </div>
</section>

<section id="compare">
  <h2><span class="no">05</span>FlashAttention-1 vs 2 vs 3 徹底比較表</h2>
  <table>
    <thead>
      <tr>
        <th>比較軸</th>
        <th>FlashAttention-1<br><span class="note">Dao et al., NeurIPS 2022</span></th>
        <th>FlashAttention-2<br><span class="note">Dao, ICLR 2024</span></th>
        <th>FlashAttention-3<br><span class="note">Shah et al., NeurIPS 2024</span></th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>ターゲット GPU</strong></td>
        <td>Ampere (A100) / Turing</td>
        <td>Ampere (A100) / Ada / Hopper</td>
        <td><strong>Hopper (H100)</strong>（TMA + WGMMA 前提）</td>
      </tr>
      <tr>
        <td><strong>ループ順序</strong></td>
        <td>外：\(K, V\) ブロック ／ 内：\(Q\) ブロック<br>（毎回 \(O_i\) を HBM へ読み書き）</td>
        <td><strong>外：\(Q\) ブロック ／ 内：\(K, V\) ブロック</strong><br>（\(O_i\) を SRAM に常駐させ最後に 1 回だけ書く）</td>
        <td>FA-2 と同じく \(Q\) 外側 ＋ <strong>循環バッファで非同期パイプライン化</strong></td>
      </tr>
      <tr>
        <td><strong>並列化の軸</strong></td>
        <td>バッチ \(B\) × ヘッド数 \(H\)</td>
        <td><strong>\(B \times H \times\) シーケンス長ブロック \(T_r\)</strong>（長文・小バッチでも全 SM が埋まる）</td>
        <td>左記に加え <strong>Warp Specialization</strong>（Producer / Consumer 役割分担）</td>
      </tr>
      <tr>
        <td><strong>ワープ分割</strong></td>
        <td>Split-K（SRAM 上でワープ間リダクション通信が必要）</td>
        <td><strong>Split-Q</strong>（各ワープが独立した \(Q\) 行を担当し共有メモリ同期ゼロ）</td>
        <td>Warpgroup 単位の <strong>Ping-Pong スケジューリング</strong></td>
      </tr>
      <tr>
        <td><strong>非 Matmul FLOPs 対策</strong></td>
        <td>毎内側反復で \(\mathrm{diag}(\ell_i)^{-1}\) を掛けていた</td>
        <td><strong>ループ末尾で 1 回だけ \(\ell_i\) で割る</strong>（Tensor Core 比 16 倍遅いベクタ演算を削減）</td>
        <td><strong>GEMM と Softmax (MUFU.EX2) を別 Warpgroup で完全オーバーラップ</strong></td>
      </tr>
      <tr>
        <td><strong>低精度 FP8</strong></td>
        <td>なし（FP16 / BF16）</td>
        <td>なし（FP16 / BF16）</td>
        <td><strong>Block-wise FP8 + Incoherent Processing（Hadamard 回転）</strong>で外れ値を分散し誤差 2.6 倍削減</td>
      </tr>
      <tr>
        <td><strong>達成性能（H100 / A100）</strong></td>
        <td>A100 FP16 理論の ~25–40%</td>
        <td>A100 FP16 理論の <strong>50–73%</strong>（FA-1 比 ~2×）</td>
        <td>H100 FP16 <strong>~740 TFLOPS (75%)</strong> ／ FP8 <strong>~1.2 PFLOPS</strong></td>
      </tr>
    </tbody>
  </table>
  <p class="note">この比較は 3 まで。Blackwell（B200）向けの FlashAttention-4 が 2026 年 3 月に公開されています（<a href="https://arxiv.org/abs/2603.05451">arXiv:2603.05451</a>）。</p>
</section>

<section id="triton">
  <h2><span class="no">06</span>35 行で読む FlashAttention-2 の Triton カーネル骨格</h2>
  <p>実際の Triton カーネルで「外ループなし（ブロック並列）＋内ループで \(K, V\) を流し込みながら Online Softmax を回す」構造を最小コードで見ると、数式と GPU 実装が 1 対 1 で対応することが分かります。</p>
<pre><code>@triton.jit
def flash_attn_v2_fwd(Q, K, V, O, L, stride_qn, stride_kn, N, d: tl.constexpr,
                      B_r: tl.constexpr, B_c: tl.constexpr, scale):
    pid_q = tl.program_id(0)                     # 外ループの代わり: 各ブロックが Q_i を1つ担当 (FA-2)
    q_idx = pid_q * B_r + tl.arange(0, B_r)
    d_idx = tl.arange(0, d)

    # 1. Q_i を一度だけ HBM -> SRAM (レジスタ) へロードして常駐させる
    q_tile = tl.load(Q + q_idx[:, None] * stride_qn + d_idx[None, :])

    # 2. Online Softmax の走行状態を FP32 レジスタで初期化
    m_i = tl.full([B_r], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([B_r], dtype=tl.float32)
    acc = tl.zeros([B_r, d], dtype=tl.float32)   # 未正規化出力 O_tilde_i

    # 3. 内ループ: K_j, V_j を B_c 行ずつストリーミング読込（N×N は HBM に一切書かない）
    for start_k in range(0, N, B_c):
        k_idx = start_k + tl.arange(0, B_c)
        k_tile = tl.load(K + k_idx[:, None] * stride_kn + d_idx[None, :])
        v_tile = tl.load(V + k_idx[:, None] * stride_kn + d_idx[None, :])

        s_ij = tl.dot(q_tile, tl.trans(k_tile)) * scale         # [B_r, B_c] on Tensor Core
        m_new = tl.maximum(m_i, tl.max(s_ij, axis=1))           # 新しい最大値
        p_tilde = tl.exp(s_ij - m_new[:, None])                 # 未正規化重み
        alpha = tl.exp(m_i - m_new)                             # 過去ブロックの再スケーリング係数

        l_i = alpha * l_i + tl.sum(p_tilde, axis=1)             # 分母を厳密更新
        acc = acc * alpha[:, None] + tl.dot(p_tilde.to(v_tile.dtype), v_tile)
        m_i = m_new

    # 4. ループ外で 1 回だけ正規化し、O_i と logsumexp L_i を HBM へ書き出す
    o_tile = acc / l_i[:, None]
    tl.store(O + q_idx[:, None] * stride_qn + d_idx[None, :], o_tile.to(O.dtype.element_ty))
    tl.store(L + q_idx, m_i + tl.log(l_i))                      # 逆伝播の再計算用に O(N) だけ保存</code></pre>
  <p class="note">Triton カーネルから PTX / SASS・RTX 5070 での共有メモリバンク衝突・実測プロファイリングまで掘り下げたい方は → <a href="https://researchnote.org/gpu/">GPU 解剖ノート（RTX 5070 実測）</a> ／ Tensor Core とシストリックアレイの位置づけは → <a href="https://researchnote.org/arch-map/">計算機アーキテクチャ 11 領域の地図</a> も参照してください。</p>
</section>

<section id="faq">
  <h2><span class="no">07</span>よくある質問</h2>
  <details><summary>FlashAttention を使うと推論（Decode 時の KV キャッシュ）も速くなりますか？</summary><p>プロンプト処理（Prefill）では劇的に効きます。一方、1 トークンずつ生成する Decode 時（\(Q\) の長さが 1）は通常の FA-2 だと並列度が足りなくなるため、KV 側を分割して並列化する <strong>FlashDecoding / FlashAttention-3 Split-KV</strong> や <strong>PagedAttention (vLLM)</strong> を組み合わせます。</p></details>
  <details><summary>PyTorch ではどうやって有効化しますか？</summary><p>PyTorch 2.0 以降の <code>torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)</code> が、FP16/BF16 の対応 GPU 上で自動的に FlashAttention-2（または cuDNN / Memory-Efficient Attention）バックエンドを選択します。</p></details>
  <details><summary>Causal Mask（自己回帰マスク）のときはさらに速くなりますか？</summary><p>はい。下三角より上（未来のトークン）のブロック \((i, j)\)（\(j > i\)）は計算自体を丸ごとスキップできるため、計算量・HBM 転送量ともに約半分（実効約 1.7〜1.9 倍高速化）になります。</p></details>
</section>

</main>

<script>
(function(){
  // ===== LAB 1: HBM <-> SRAM Tiling Animation =====
  const cv = document.getElementById('cvAnim');
  const ctx = cv.getContext('2d');
  const GRID = 4; // 4x4 tiles
  let mode = 'fa2';
  let step = 0;
  let playing = true;
  let timer = null;

  function maxSteps() {
    if (mode === 'standard') return 4;
    return GRID * GRID;
  }

  function stepInfo() {
    if (mode === 'standard') {
      const stages = [
        {name:'1/4: S = QKᵀ を計算して HBM へ書き出し', tile:'全 N×N 行列', mat:'書き出し発生！(N×N)', io:'Read Q,K + Write S (N²)', desc:'標準 Attention は N×N の巨大行列 S をそのまま遅い HBM へ書き出します。'},
        {name:'2/4: HBM から S を再読込 → Softmax → P を HBM へ書出', tile:'全 N×N 行列', mat:'書き出し発生！(2×N×N)', io:'Read S (N²) + Write P (N²)', desc:'Softmax のためだけに巨大な S を HBM から読み直し、P をまた HBM へ書きます。'},
        {name:'3/4: HBM から P, V を読み込み O = PV を計算', tile:'全 N×N 行列', mat:'HBM 圧迫中 (N×N)', io:'Read P (N²), V + Write O', desc:'すでに HBM 帯域が飽和し、高速な Tensor Core はデータ待ちで遊んでいます。'},
        {name:'4/4: 完了（学習時は逆伝播のため P を HBM に保持）', tile:'完了', mat:'O(N²) メモリ消費！', io:'合計 ~4N² 回の HBM 往復', desc:'シーケンス長 N が 2 倍になるとメモリも HBM 通信も 4 倍に爆発し、すぐ OOM します。'},
      ];
      return stages[step % 4];
    }
    const idx = step % (GRID * GRID);
    let i, j;
    if (mode === 'fa1') {
      j = Math.floor(idx / GRID);
      i = idx % GRID;
      return {
        name: `ステップ ${idx + 1} / ${GRID * GRID}（外ループ K_${j},V_${j} → 内ループ Q_${i}）`,
        tile: `Q_${i} × K_${j}, V_${j}`,
        mat: 'ゼロ！（SRAM 内で即時破棄）',
        io: `累積タイル転送 ${(idx + 1)} / 16（O_${i} は毎回 HBM 更新）`,
        desc: `FA-1：K_${j}, V_${j} を SRAM に置き、Q_${i} を順に読み込みます。S_${i}${j} は SRAM 上で Online Softmax に吸収されて消えるため、HBM に N×N は一切書きません。ただし O_${i} の読み書きが外側ループ分だけ発生します。`,
        i, j
      };
    }
    i = Math.floor(idx / GRID);
    j = idx % GRID;
    return {
      name: `ステップ ${idx + 1} / ${GRID * GRID}（外ループ Q_${i} → 内ループ K_${j},V_${j}）`,
      tile: `Q_${i} × K_${j}, V_${j}`,
      mat: 'ゼロ！（SRAM 内で即時破棄）',
      io: `Q_${i}, O_${i} は SRAM 常駐（最後に 1 回だけ HBM 書出）`,
      desc: `FA-2：Q_${i} と未正規化出力 Õ_${i} を SRAM に常駐させ、K_${j}, V_${j} をストリーム読込。α = exp(m_old − m_new) で過去ブロックを厳密修正し、j=3 完了時だけ l_${i} で割って HBM へ書き出します！`,
      i, j
    };
  }

  function drawBox(x, y, w, h, fill, stroke, radius=8) {
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, radius);
    ctx.fillStyle = fill; ctx.fill();
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 2; ctx.stroke(); }
  }

  function drawAnim() {
    const info = stepInfo();
    ctx.fillStyle = '#0b101d';
    ctx.fillRect(0, 0, cv.width, cv.height);

    // Left panel: HBM
    drawBox(18, 18, 430, 374, '#131b2e', '#f87171', 14);
    ctx.fillStyle = '#f87171';
    ctx.font = 'bold 16px sans-serif';
    ctx.fillText('HBM（大容量・低速：0.6〜3.3 TB/s）', 34, 46);

    // Right panel: On-Chip SRAM
    drawBox(520, 18, 422, 374, '#0f2422', '#34d399', 14);
    ctx.fillStyle = '#34d399';
    ctx.font = 'bold 16px sans-serif';
    ctx.fillText('On-Chip SRAM（極小・超高速：~20–33 TB/s）', 536, 46);

    // Transfer arrows in middle
    ctx.strokeStyle = '#fbbf24';
    ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(454, 175); ctx.lineTo(510, 175); ctx.stroke();
    ctx.fillStyle = '#fbbf24';
    ctx.beginPath(); ctx.moveTo(515, 175); ctx.lineTo(503, 168); ctx.lineTo(503, 182); ctx.closePath(); ctx.fill();
    ctx.font = 'bold 12px sans-serif';
    ctx.fillText(mode === 'standard' ? '巨大 N²' : '小タイル', 458, 160);

    // Draw Q, K, V, O strips in HBM
    const drawStrip = (label, x, y, activeIdx, col) => {
      ctx.fillStyle = '#cbd5e1';
      ctx.font = 'bold 13px sans-serif';
      ctx.fillText(label, x + 14, y - 6);
      for (let t = 0; t < GRID; t++) {
        const isAct = activeIdx === t || activeIdx === -2;
        drawBox(x, y + t * 34, 46, 28, isAct ? col : '#1e293b', isAct ? '#fff' : '#475569', 5);
        ctx.fillStyle = isAct ? '#fff' : '#94a3b8';
        ctx.font = 'bold 11px monospace';
        ctx.fillText(`${label}${t}`, x + 12, y + t * 34 + 18);
      }
    };

    const qAct = mode === 'standard' ? -2 : info.i;
    const kvAct = mode === 'standard' ? -2 : info.j;
    drawStrip('Q', 36, 86, qAct, '#2563eb');
    drawStrip('K', 94, 86, kvAct, '#7c3aed');
    drawStrip('V', 152, 86, kvAct, '#059669');
    drawStrip('O', 210, 86, mode === 'standard' ? (step >= 2 ? -2 : -1) : info.i, '#d97706');

    // Middle HBM area: N x N matrix status
    const mx = 276, my = 86, mw = 152, mh = 152;
    if (mode === 'standard') {
      drawBox(mx, my, mw, mh, step >= 0 ? 'rgba(220,38,38,0.28)' : '#1e293b', '#ef4444', 8);
      ctx.fillStyle = '#fca5a5';
      ctx.font = 'bold 14px sans-serif';
      ctx.fillText('S, P (N × N)', mx + 32, my + 66);
      ctx.font = '12px sans-serif';
      ctx.fillText('HBM に実体化！', mx + 28, my + 90);
      ctx.fillText('O(N²) で OOM 原因', mx + 20, my + 112);
    } else {
      drawBox(mx, my, mw, mh, '#0f172a', '#334155', 8);
      ctx.fillStyle = '#34d399';
      ctx.font = 'bold 13px sans-serif';
      ctx.fillText('N × N 行列なし', mx + 26, my + 64);
      ctx.fillStyle = '#94a3b8';
      ctx.font = '12px sans-serif';
      ctx.fillText('HBM に保存するのは', mx + 18, my + 88);
      ctx.fillText('O と L = m+log(l)', mx + 20, my + 108);
      ctx.fillText('のみ → O(N)', mx + 38, my + 128);
    }

    // Completed tile map (bottom of HBM panel, conceptual progress)
    ctx.fillStyle = '#94a3b8';
    ctx.font = 'bold 12px sans-serif';
    ctx.fillText('計算進捗（概念上の (i, j) ブロック対応）', 36, 260);
    for (let r = 0; r < GRID; r++) {
      for (let c = 0; c < GRID; c++) {
        let done = false, cur = false;
        if (mode === 'standard') {
          done = step >= 2; cur = step < 2;
        } else if (mode === 'fa1') {
          const id = c * GRID + r;
          done = id < step; cur = id === step;
        } else {
          const id = r * GRID + c;
          done = id < step; cur = id === step;
        }
        const bx = 36 + c * 32, by = 272 + r * 26;
        drawBox(bx, by, 26, 20, cur ? '#fbbf24' : (done ? '#10b981' : '#1e293b'), cur ? '#fff' : '#334155', 4);
      }
    }
    ctx.fillStyle = '#cbd5e1';
    ctx.font = '12px sans-serif';
    ctx.fillText('■ 黄 = 現在処理中', 180, 294);
    ctx.fillText('■ 緑 = 計算完了', 180, 318);
    ctx.fillText(mode === 'fa2' ? '※FA-2は行ごと独立並列' : (mode === 'fa1' ? '※FA-1は列ごと外側ループ' : '※標準は一括でHBM往復'), 180, 344);

    // Right panel (SRAM) contents
    if (mode === 'standard') {
      drawBox(540, 86, 382, 130, '#1e293b', '#64748b', 10);
      ctx.fillStyle = '#e2e8f0';
      ctx.font = 'bold 14px sans-serif';
      ctx.fillText('標準 Attention の SRAM 使い方（非効率）', 560, 118);
      ctx.fillStyle = '#cbd5e1';
      ctx.font = '13px sans-serif';
      ctx.fillText('1. QKᵀ の一部を計算 → すぐ HBM へ書き戻す', 560, 148);
      ctx.fillText('2. Softmax で HBM から再読込 → また HBM へ書戻', 560, 174);
      ctx.fillText('3. Tensor Core は大半の時間メモリ待ち', 560, 200);
    } else {
      drawBox(540, 74, 110, 62, '#1d4ed8', '#93c5fd', 8);
      ctx.fillStyle = '#fff'; ctx.font = 'bold 14px monospace';
      ctx.fillText(`Q_${info.i}`, 580, 100);
      ctx.font = '11px sans-serif'; ctx.fillText(mode === 'fa2' ? 'SRAM常駐' : '都度読込', 568, 122);

      drawBox(666, 74, 110, 62, '#6d28d9', '#c4b5fd', 8);
      ctx.fillStyle = '#fff'; ctx.font = 'bold 14px monospace';
      ctx.fillText(`K_${info.j}`, 706, 100);
      ctx.font = '11px sans-serif'; ctx.fillText(mode === 'fa1' ? 'SRAM常駐' : 'ストリーム', 690, 122);

      drawBox(792, 74, 126, 62, '#047857', '#6ee7b7', 8);
      ctx.fillStyle = '#fff'; ctx.font = 'bold 14px monospace';
      ctx.fillText(`V_${info.j}`, 840, 100);
      ctx.font = '11px sans-serif'; ctx.fillText(mode === 'fa1' ? 'SRAM常駐' : 'ストリーム', 824, 122);

      // On-chip fused computation box
      drawBox(540, 156, 378, 214, '#132a26', '#34d399', 10);
      ctx.fillStyle = '#6ee7b7';
      ctx.font = 'bold 14px sans-serif';
      ctx.fillText(`SRAM 内 Fused 演算（タイル (${info.i}, ${info.j})）`, 558, 184);
      ctx.fillStyle = '#f8fafc';
      ctx.font = '13px monospace';
      ctx.fillText(`1. S_${info.i}${info.j} = Q_${info.i} · K_${info.j}ᵀ / √d   (Tensor Core)`, 558, 216);
      ctx.fillText(`2. m_new = max(m_${info.i}, rowmax(S_${info.i}${info.j}))`, 558, 244);
      ctx.fillText(`3. α = exp(m_old - m_new)   ← 過去を修正`, 558, 272);
      ctx.fillText(`4. l_${info.i} ← α·l_${info.i} + rowsum(exp(S - m_new))`, 558, 300);
      ctx.fillText(`5. Õ_${info.i} ← α·Õ_${info.i} + P̃_${info.i}${info.j} · V_${info.j}`, 558, 328);
      ctx.fillStyle = '#fbbf24';
      ctx.font = 'bold 12px sans-serif';
      const tailNote = mode === 'fa2'
        ? (info.j === GRID - 1 ? `★ j=3 完了！ここで 1 回だけ O_${info.i} = Õ_${info.i} / l_${info.i} を HBM へ書出` : '※ Õ はまだ HBM に書かず SRAM 内に保持')
        : `※ FA-1: O_${info.i} を HBM へ中間更新（FA-2 で改善）`;
      ctx.fillText(tailNote, 558, 356);
    }

    document.getElementById('stStep').textContent = info.name;
    document.getElementById('stTile').textContent = info.tile;
    document.getElementById('stMat').textContent = info.mat;
    document.getElementById('stIo').textContent = info.io;
    document.getElementById('stExplain').textContent = info.desc;
  }

  function tick() {
    step = (step + 1) % maxSteps();
    drawAnim();
  }
  function startTimer() {
    stopTimer();
    timer = setInterval(tick, 1250);
  }
  function stopTimer() {
    if (timer) { clearInterval(timer); timer = null; }
  }

  document.querySelectorAll('[data-mode]').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('[data-mode]').forEach(b => b.classList.remove('on'));
      btn.classList.add('on');
      mode = btn.dataset.mode;
      step = 0;
      drawAnim();
    });
  });
  document.getElementById('btnPlay').addEventListener('click', e => {
    playing = !playing;
    e.target.textContent = playing ? '⏸ 一時停止' : '▶ 再生';
    if (playing) startTimer(); else stopTimer();
  });
  document.getElementById('btnStep').addEventListener('click', () => {
    playing = false;
    document.getElementById('btnPlay').textContent = '▶ 再生';
    stopTimer();
    tick();
  });
  document.getElementById('btnResetAnim').addEventListener('click', () => {
    step = 0;
    drawAnim();
  });
  drawAnim();
  startTimer();

  // ===== LAB 2: GPU Memory & HBM IO Calculator =====
  const GPUS = {
    rtx5070: {name:'RTX 5070', vram:12, bw:672, sramKB:128, tflops:61.7},
    rtx5090: {name:'RTX 5090', vram:32, bw:1792, sramKB:128, tflops:209.5},
    a100:    {name:'A100 80GB', vram:80, bw:2039, sramKB:192, tflops:312},
    h100:    {name:'H100 80GB', vram:80, bw:3350, sramKB:228, tflops:989},
    b200:    {name:'B200 192GB', vram:192, bw:8000, sramKB:228, tflops:2250},
  };

  function fmtBytes(bytes) {
    const gb = bytes / (1024 ** 3);
    if (gb >= 1) return gb.toFixed(2) + ' GB';
    const mb = bytes / (1024 ** 2);
    return mb.toFixed(1) + ' MB';
  }

  function updateCalc() {
    const gpu = GPUS[document.getElementById('gpuSel').value];
    const N = 1 << (+document.getElementById('seqPow').value);
    const B = +document.getElementById('batch').value;
    const H = +document.getElementById('heads').value;
    const d = +document.getElementById('hdim').value;
    const dt = +document.getElementById('dtype').value;

    document.getElementById('vSeq').textContent = N.toLocaleString();
    document.getElementById('vBatch').textContent = B;
    document.getElementById('vHeads').textContent = H;

    // Standard Attention activation memory (training): Q,K,V,O (4*B*H*N*d*dt) + S,P (2*B*H*N*N*dt) + dropout mask (B*H*N*N*1)
    const qkvoBytes = 4 * B * H * N * d * dt;
    const stdMatBytes = B * H * N * N * (2 * dt + 1);
    const stdMem = qkvoBytes + stdMatBytes;

    // FlashAttention memory: Q,K,V,O + logsumexp L (FP32: B*H*N*4)
    const faMem = qkvoBytes + B * H * N * 4;

    // HBM IO (forward pass, bytes):
    // Standard: read Q,K (2BHNd) + write S (BHN^2) + read S (BHN^2) + write P (BHN^2) + read P,V (BHN^2 + BHNd) + write O (BHNd)
    const stdIo = (4 * B * H * N * d + 4 * B * H * N * N) * dt;
    // FlashAttention-2: tiles B_r, B_c chosen to fit SRAM
    const sramElems = (gpu.sramKB * 1024) / dt;
    const bc = Math.max(32, Math.min(128, Math.floor(sramElems / (4 * d))));
    const br = Math.max(32, Math.min(128, bc));
    // Read Q once + write O once (2*BHNd) + for each Q block (N/Br), read K,V (2*N*d) -> 2*BHNd + 2*BH*(N/Br)*N*d
    const faIo = (2 * B * H * N * d + 2 * B * H * (N / br) * N * d) * dt;

    // Forward FLOPs: 4 * B * H * N * N * d (QK^T + PV)
    const flops = 4 * B * H * N * N * d;
    const aiStd = flops / stdIo;
    const aiFa = flops / faIo;
    const ridge = (gpu.tflops * 1e12) / (gpu.bw * 1e9);

    const maxScale = Math.max(stdMem, gpu.vram * (1024 ** 3));
    document.getElementById('lblStdMem').textContent = fmtBytes(stdMem) + (stdMem > gpu.vram * 1024**3 ? '  ⚠ OOM!' : '');
    document.getElementById('lblFaMem').textContent = fmtBytes(faMem) + (faMem > gpu.vram * 1024**3 ? '  ⚠ OOM!' : '  ✓ 余裕');
    document.getElementById('barStd').style.width = Math.min(100, (stdMem / maxScale) * 100).toFixed(1) + '%';
    document.getElementById('barFa').style.width = Math.max(2, Math.min(100, (faMem / maxScale) * 100)).toFixed(1) + '%';

    document.getElementById('cMemRatio').textContent = (stdMem / faMem).toFixed(1) + '× 削減';
    document.getElementById('cIoRatio').textContent = (stdIo / faIo).toFixed(1) + '× 削減';
    document.getElementById('cAiStd').textContent = aiStd.toFixed(1) + ' FLOP/B';
    document.getElementById('cAiFa').textContent = aiFa.toFixed(1) + ' FLOP/B';

    const stdOom = stdMem > gpu.vram * 1024**3;
    const faOom = faMem > gpu.vram * 1024**3;
    const faComputeBound = aiFa >= ridge;
    document.getElementById('cVerdict').innerHTML =
      `<strong>${gpu.name}（VRAM ${gpu.vram} GB, Ridge Point ≈ ${ridge.toFixed(0)} FLOP/B）</strong>：` +
      (faOom ? `標準 Attention は ${fmtBytes(stdMem)}、FlashAttention でも <strong>${fmtBytes(faMem)}</strong> が必要で、<strong>どちらもこの GPU 1 枚には載りません</strong>。` : stdOom ? `標準 Attention は <strong>${fmtBytes(stdMem)} で即 OOM</strong> しますが、FlashAttention なら <strong>${fmtBytes(faMem)}</strong> で動作します。` : `標準 Attention は ${fmtBytes(stdMem)} 消費しますが、FlashAttention は ${fmtBytes(faMem)} で済みます。`) +
      ` 算術強度は ${aiStd.toFixed(1)} → <strong>${aiFa.toFixed(1)} FLOP/B</strong> へ跳ね上がり、` +
      (faComputeBound ? '<strong>演算律速（Tensor Core フル稼働領域）へ到達</strong>します！' : 'メモリ律速の負荷を大幅に軽減できます。');
  }

  ['gpuSel','seqPow','batch','heads','hdim','dtype'].forEach(id => {
    document.getElementById(id).addEventListener('input', updateCalc);
    document.getElementById(id).addEventListener('change', updateCalc);
  });
  updateCalc();
})();
</script>
<script async src="https://unei-dash.web.app/contact.js" data-site="flash-attention"></script>
<script async src="https://unei-dash.web.app/pv.js" data-site="flash-attention"></script>
</body>
</html>
'''


def main():
    make_og_image(PUB / 'og.png')
    html_out = HTML_TEMPLATE.replace('__TECH_LD__', TECH_LD).replace('__FAQ_LD__', FAQ_LD)
    (PUB / 'index.html').write_text(html_out, encoding='utf-8')
    import en_page
    en_out = en_page.build_en(PUB, html_out)
    print(f'Built flash-attention: {PUB / "index.html"} ({len(html_out)} bytes) + en/ ({len(en_out)} bytes) + og.png')


if __name__ == '__main__':
    main()
