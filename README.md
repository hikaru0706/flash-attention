# FlashAttention 1 / 2 / 3 Interactive Tiled SRAM & Online Softmax Lab (`flash-attention`)

- Live: https://researchnote.org/flash-attention/
- Build: `python3 build_site.py`

Interactive visual & mathematical guide to FlashAttention-1 (NeurIPS 2022), FlashAttention-2 (ICLR 2024), and FlashAttention-3 (NeurIPS 2024):
- HBM ↔ On-Chip SRAM tiling step animation (Standard Attention vs FA-1 vs FA-2)
- Exact KaTeX derivation of Online Softmax + 4-element exact numerical verification
- GPU Memory & HBM I/O / Roofline Arithmetic Intensity calculator (RTX 5070 / RTX 5090 / A100 / H100 / B200)
- FA-1 vs FA-2 vs FA-3 architectural comparison table & minimal 35-line Triton forward kernel walkthrough
