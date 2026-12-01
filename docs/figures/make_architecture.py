"""Generates docs/figures/architecture.svg (render to PNG with rsvg-convert).
Usage: python make_architecture.py architecture.svg
"""
import sys
OUT = sys.argv[1] if len(sys.argv) > 1 else "architecture.svg"
C = {"gnn": ("#FBE3D2", "#D9722B", "#E8955A"), "plm": ("#FFF3C4", "#C99700", "#F5B800"),
     "llm": ("#E9DDF8", "#7A4BC2", "#A47BE0"), "omx": ("#DCE8F8", "#3A6CB5", "#6C9BDE"),
     "gray": ("#EEE", "#666", "#9AA0A6"), "gray2": ("#EEE", "#666", "#C3C7CB")}
o = []
add = o.append
def box(x, y, w, h, fill, stroke, r=14, sw=2, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')
def text(x, y, s, size=15, w="400", fill="#222", anchor="middle", it=False):
    st = ' font-style="italic"' if it else ""
    add(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{w}" fill="{fill}" text-anchor="{anchor}"{st}>{s}</text>')
def lines(x, y, ls, size=15, lh=19, **k):
    for i, s in enumerate(ls):
        text(x, y + i * lh, s, size=size, **k)
def arrow(x1, y1, x2, y2, col="#555", sw=2.2):
    add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" stroke-width="{sw}" marker-end="url(#a)"/>')
def path(d, col="#555", sw=2.2, end=True):
    m = ' marker-end="url(#a)"' if end else ""
    add(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{sw}"{m}/>')
def vec(x, y, w, h, col, cell=10):
    """Column vector: a tall strip split into small cells."""
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{col[2]}" stroke="{col[1]}" stroke-width="1.8"/>')
    yy = y + cell
    while yy < y + h - 1:
        add(f'<line x1="{x}" y1="{yy}" x2="{x+w}" y2="{yy}" stroke="#fff" stroke-width="1.2" opacity="0.8"/>')
        yy += cell
def mlp(x0, y0, w, h, sizes, col):
    """Fully connected diagram; layers with size > 4 show 3 nodes, dots, 1 node."""
    n = len(sizes)
    xs = [x0 + i * (w / (n - 1)) for i in range(n)]
    def nodes(sz):
        if sz == "K": sz = 5
        if sz == 1: return [y0 + h / 2]
        if sz <= 4: return [y0 + h * (j + 0.5) / sz for j in range(sz)]
        return [y0 + h * f for f in (0.08, 0.3, 0.52, 0.92)]
    ys = [nodes(s) for s in sizes]
    for i in range(n - 1):
        for ya in ys[i]:
            for yb in ys[i + 1]:
                add(f'<line x1="{xs[i]}" y1="{ya}" x2="{xs[i+1]}" y2="{yb}" stroke="#bbb" stroke-width="0.8"/>')
    for i, s in enumerate(sizes):
        big = s == "K" or s > 4
        for j, y in enumerate(ys[i]):
            if big and j == 2:
                text(xs[i], y + 6, "⋮", 16, "700", fill="#666")
            else:
                add(f'<circle cx="{xs[i]}" cy="{y}" r="8" fill="#fff" stroke="{col}" stroke-width="2"/>')
        lab = "K" if s == "K" else str(s)
        text(xs[i], y0 - 8, lab, 13, "700", fill=col)

W, H = 2120, 940
add(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="Inter, DejaVu Sans, Arial, sans-serif">')
add('<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#555"/></marker></defs>')
add(f'<rect width="{W}" height="{H}" fill="#fff"/>')
text(30, 38, "SynerTox: multimodal drug-pair synergy and side-effect model", 24, "700", anchor="start")
text(30, 62, "Work in progress. Vector sizes and MLP layer sizes are illustrative and will be tuned.", 14, fill="#777", anchor="start", it=True)
box(1560, 22, 36, 24, "#fff", "#555", r=6, sw=2, dash="6 4")
text(1608, 40, "dashed outline = open design decision (source or model not yet chosen)", 14, fill="#444", anchor="start")

rows = [
 ("gnn", 100, "Drug A and Drug B (both through the same encoders)", "SMILES of A and B", "as molecular graphs", "Graph Attention Network", "(shared weights for A and B)", "512-D", "z_gnn"),
 ("plm", 240, "Drug targets", "protein sequences (FASTA)", "target source: open", "ESM-2 protein LM", "(frozen, pooled over targets)", "1280-D", "z_plm"),
 ("llm", 380, "Drug text", "public biomedical literature", "about the drug", "Literature LLM encoder", "(frozen; model: open)", "1024-D", "z_llm"),
 ("omx", 560, "Cancer cell line", "gene expression profile", "O'Neil via TDC", "MLP or autoencoder", "(cell-line level, one per row)", "256-D", "z_cell"),
]
for key, y, ttl, in1, in2, enc1, enc2, dim, zn in rows:
    f, s_, m = C[key]
    box(30, y, 600, 120, f, s_, sw=2.5)
    text(46, y + 22, ttl, 15, "700", fill=s_, anchor="start")
    box(46, y + 36, 190, 70, "#fff", s_, r=10, sw=1.8, dash="6 4" if "open" in in2 else None)
    lines(141, y + 66, [in1, in2], 13, 18)
    arrow(238, y + 71, 272, y + 71, s_)
    box(274, y + 36, 200, 70, "#fff", s_, r=10, sw=1.8, dash="6 4" if "open" in enc2 else None)
    text(374, y + 64, enc1, 14, "700")
    text(374, y + 84, enc2, 12, fill="#444")
    arrow(476, y + 71, 506, y + 71, s_)
    text(524, y + 30, dim, 12, "700", fill=s_)
    vec(510, y + 36, 28, 70, C[key], 10)
    arrow(540, y + 71, 662, y + 71, s_)
    box(664, y + 44, 84, 54, "#fff", s_, r=10, sw=1.8)
    lines(706, y + 66, ["Linear", "to 256-D"], 12, 16)
    arrow(750, y + 71, 782, y + 71, s_)
    vec(784, y + 36, 30, 70, C[key], 10)
    text(799, y + 30, zn.replace("_", "<tspan baseline-shift=\"sub\" font-size=\"10\">", 1) + "</tspan>", 13, "700", fill=s_)
    text(799, y + 119, "256-D", 12, "700", fill=s_)

# concatenated per-drug vector h (768-D)
text(917, 180, "Concatenate", 13, "700")
text(917, 197, "per drug", 12, fill="#555")
vec(900, 206, 34, 80, C["gnn"], 10); vec(900, 286, 34, 80, C["plm"], 10); vec(900, 366, 34, 80, C["llm"], 10)
add('<rect x="900" y="206" width="34" height="240" fill="none" stroke="#333" stroke-width="2.2"/>')
text(917, 466, "h", 15, "700"); text(917, 484, "768-D", 12, "700")
text(917, 502, "(for A, and for B)", 11, fill="#555")
path("M 816 171 L 860 171 L 860 246 L 898 246", C["gnn"][1])
path("M 816 311 L 898 326", C["plm"][1])
path("M 816 451 L 860 451 L 860 406 L 898 406", C["llm"][1])

# pooling
box(980, 245, 170, 160, "#F4F4F4", "#666", sw=2.5)
text(1065, 272, "Symmetric pair", 14, "700"); text(1065, 290, "pooling", 14, "700")
lines(1065, 316, ["[ h_A + h_B ;", "h_A ⊙ h_B ]"], 14, 20)
lines(1065, 366, ["(A,B) = (B,A)", "by construction"], 12, 16, fill="#555")
arrow(936, 326, 978, 326, "#555")
# pooled long vector
text(1207, 218, "Pooled pair", 13, "700"); text(1207, 235, "1536-D", 12, "700")
vec(1192, 245, 30, 80, C["gray"], 10); vec(1192, 325, 30, 80, C["gray2"], 10)
add('<rect x="1192" y="245" width="30" height="160" fill="none" stroke="#333" stroke-width="2.2"/>')
text(1207, 424, "sum | product", 11, fill="#555")
arrow(1152, 326, 1190, 326, "#555")

# toxicity input (1536) and synergy input (1792)
text(1305, 102, "1536-D", 12, "700")
vec(1290, 110, 30, 100, C["gray"], 10)
add('<rect x="1290" y="110" width="30" height="100" fill="none" stroke="#333" stroke-width="2.2"/>')
path("M 1224 270 L 1256 270 L 1256 160 L 1288 160", "#3C8A4A")
text(1305, 292, "1792-D", 12, "700")
vec(1290, 300, 30, 100, C["gray"], 10); vec(1290, 400, 30, 22, C["omx"], 10)
add('<rect x="1290" y="300" width="30" height="122" fill="none" stroke="#333" stroke-width="2.2"/>')
text(1305, 440, "pooled", 11, fill="#555"); text(1305, 454, "+ z_cell", 11, fill=C["omx"][1])
path("M 1224 380 L 1256 380 L 1256 350 L 1288 350", "#B24545")
path("M 816 631 L 1305 631 L 1305 466", C["omx"][1])
text(1060, 621, "z_cell goes to the synergy head only", 12, fill=C["omx"][1])

# heads (boxes kept, MLP diagram inside)
box(1350, 80, 430, 190, "#EEF6EE", "#3C8A4A", sw=2.5)
text(1565, 104, "Toxicity head (feed-forward MLP)", 15, "700", fill="#2F6F3B")
mlp(1395, 140, 340, 85, [1536, 512, 256, "K"], "#3C8A4A")
text(1565, 246, "Input: pooled pair (1536-D), no cell line", 12, fill="#333")
text(1565, 262, "Output: K side-effect logits", 12, fill="#333")
box(1350, 290, 430, 250, "#FDEEEE", "#B24545", sw=2.5)
text(1565, 314, "Synergy head (feed-forward MLP)", 15, "700", fill="#8C2F2F")
mlp(1395, 360, 340, 120, [1792, 1024, 512, 64, 1], "#B24545")
text(1565, 500, "Input: pooled pair + cell-line embedding (1792-D)", 12, fill="#333")
text(1565, 516, "Output: one synergy score", 12, fill="#333")
text(1565, 532, "hidden sizes are an example (e.g. 1792, 1024, 512, 64, 1)", 11, fill="#777", it=True)
arrow(1322, 160, 1348, 160, "#3C8A4A"); arrow(1322, 360, 1348, 360, "#B24545")

# outputs and calibration
box(1830, 110, 250, 110, "#fff", "#3C8A4A", sw=2)
lines(1955, 138, ["Side-effect probabilities", "top-K UMLS codes", "(HODDI v2 labels)"], 13, 19)
box(1830, 340, 250, 110, "#fff", "#B24545", sw=2)
lines(1955, 368, ["Synergy score", "regression target", "(O'Neil via TDC)"], 13, 19)
arrow(1782, 165, 1828, 165, "#3C8A4A"); arrow(1782, 395, 1828, 395, "#B24545")
box(1830, 570, 250, 150, "#fff", "#444", sw=2.5, dash="8 5")
text(1955, 598, "Calibration and uncertainty", 14, "700")
lines(1955, 622, ["synergy: interval coverage", "toxicity: reliability, ECE", "ensembles or conformal", "(under distribution shift)"], 12, 17)
path("M 1955 222 L 1955 250 L 2105 250 L 2105 645 L 2082 645", "#444")
path("M 1955 452 L 1955 568", "#444")

# bottom
box(30, 745, 1000, 170, "#F7F7FA", "#888", sw=2)
text(46, 772, "Training: masked multi-task, shared drug encoders", 15, "700", anchor="start")
lines(46, 800, [
 "• Synergy rows (O'Neil via TDC): loss on the synergy head only. Toxicity loss masked.",
 "• Toxicity rows (HODDI v2 drug pairs per report): loss on the toxicity head only. Synergy loss masked.",
 "• No example carries both labels. Shared drug encoders are what couples the two tasks.",
 "• At inference the toxicity head is applied to O'Neil pairs. Pair overlap: 69 of 583 pairs have at least one co-report.",
], 13, 24, anchor="start")
box(1050, 745, 1040, 170, "#F7F7FA", "#888", sw=2)
text(1066, 772, "Evaluation hooks (see docs/EXPERIMENTS.md)", 15, "700", anchor="start")
lines(1066, 800, [
 "• Splits: leave-pair-out, leave-drug-out, leave-cell-line-out, optional leave-tissue-out.",
 "• Full-factorial modality ablations with shuffled-embedding negative controls.",
 "• Baselines: pair mean, cell-line mean, gradient boosting on ECFP + expression PCA, plain MLP.",
 "• Stratify error by Tanimoto similarity to the nearest training drug.",
], 13, 24, anchor="start")
add('</svg>')
open(OUT, "w", encoding="utf-8").write("\n".join(o))
