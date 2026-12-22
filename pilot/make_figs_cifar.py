"""Figures of the pilot study (pretrained DDPM) from runs/cifar/.
  python make_figs_cifar.py      (writes figs/fig_spectrum.pdf and figs/fig_cifar_samples.pdf)
Run cifar_spec.py first (per-eigendirection variances and their Gaussian theory)."""
import json, math, os
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "runs", "cifar"); F = os.path.join(HERE, "figs"); os.makedirs(F, exist_ok=True)
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "legend.fontsize": 6.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
# colour-blind-safe categorical palette (fixed order; the colour follows the sampler)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"

# ---------- per-eigendirection variance ratio: measured samples (solid) vs the Gaussian theory (dashed)
sp = json.load(open(os.path.join(R, "spectrum.json")))
x = [math.sqrt(a * b) for a, b in zip(sp["bin_lo"], sp["bin_hi"])]
SER = {  # key in spectrum.json: (label, colour, marker, theory key)
    "DDIM": ("DDIM", ORANGE, "o", "theory DDIM"),
    "DPM++2M": ("DPM-Solver++(2M)", AQUA, "s", "theory DPM++2M"),
    "GC": ("DPM-Solver++(2M) + GC (ours)", BLUE, "D", "theory exact"),
    "GC+GG": ("+ GC + GG, $w=0.1$ (ours)", YELLOW, "^", None),
    "GC+mean": ("+ GC + mean guidance, $w=0.1$", MAGENTA, "v", "theory GC+mean"),
}
PANELS = [("(a) solvers, 10 NFE", 10, ["DDIM", "DPM++2M", "GC"]), ("(b) solvers, 5 NFE", 5, ["DPM++2M", "GC"]),
          ("(c) guidance on GC, 10 NFE", 10, ["GC", "GC+GG", "GC+mean"])]
fig, ax = plt.subplots(1, 3, figsize=(6.75, 2.35), sharey=True)
for a, (title, nfe, keys) in zip(ax, PANELS):
    a.axhline(1, color="0.6", lw=0.6, ls=":", zorder=0)
    a.plot(x, sp["test (real)"], color="0.15", lw=1.0, marker="x", ms=3)
    for k in keys:
        lab, c, mk, th = SER[k]
        a.plot(x, sp[f"{k}-{nfe}"], color=c, lw=1.2, marker=mk, ms=3)
        if th: a.plot(x, sp[f"{th}-{nfe}"], color=c, lw=1.0, ls="--")
    a.set_xscale("log"); a.set_xlabel(r"eigenvalue $\lambda_i$ of the data covariance")
    a.set_title(title, loc="left"); a.grid(axis="y", color="0.92", lw=0.5); a.set_ylim(0, 1.6)
ax[0].set_ylabel(r"Var$(u_i^{\top} x)\,/\,\lambda_i$ of samples")
h = [Line2D([], [], color="0.15", lw=1.0, marker="x", ms=3)] + [Line2D([], [], color=SER[k][1], lw=1.2, marker=SER[k][2], ms=3) for k in SER] + \
    [Line2D([], [], color="0.4", lw=1.2), Line2D([], [], color="0.4", lw=1.0, ls="--")]
l = ["real (test images)"] + [SER[k][0] for k in SER] + ["measured", "Gaussian theory"]
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, handlelength=2.2, columnspacing=1.2, bbox_to_anchor=(0.5, 1.0))
plt.tight_layout(rect=(0, 0, 1, 0.82), w_pad=0.6); plt.savefig(os.path.join(F, "fig_spectrum.pdf")); plt.close()

# ---------- uncurated samples, 5 network evaluations, shared initial noise
S = os.path.join(R, "samples")
rows = [("DPM-Solver++(2M)", "s5__base_S5_skipquad_n2000_seed0_solverdpm2m__part0.pt"),
        ("+ GC", "s5__base_S5_skipquad_n2000_seed0_solvergc2__part0.pt"),
        ("+ GC + GG", "s5__gauss_sched0.1-0.7-0.1_S5_skipquad_n2000_seed0_solvergc2__part0.pt")]
k = 14
fig, ax = plt.subplots(len(rows), 1, figsize=(6.75, 0.62 * len(rows) + 0.05))
for a, (lab, fn) in zip(ax, rows):
    X = torch.load(os.path.join(S, fn), weights_only=True)[:k]                      # uint8 (k, 3, 32, 32)
    grid = torch.cat([torch.nn.functional.pad(X[i], (1, 1, 1, 1), value=255) for i in range(k)], dim=2)
    a.imshow(grid.permute(1, 2, 0).numpy(), interpolation="nearest"); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_visible(False)
    a.set_ylabel(lab, rotation=0, ha="right", va="center", fontsize=7)
plt.tight_layout(pad=0.2, h_pad=0.15); plt.savefig(os.path.join(F, "fig_cifar_samples.pdf"), bbox_inches="tight", dpi=300); plt.close()
print("wrote fig_spectrum.pdf, fig_cifar_samples.pdf")
