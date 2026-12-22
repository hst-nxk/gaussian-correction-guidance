"""Figures of the MNIST study from the outputs of mnist_gg.py and mnist_beta.py in runs/mnist/ (writes figs/*.pdf).

  python make_figs_mnist.py
"""
import json, os
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mnist_lib as ml
from mnist_gg import config_key, part_files

R = ml.RUNS; F = os.path.join(ml.HERE, "figs"); os.makedirs(F, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7})
C = {"v": "#1f77b4", "edm": "#d62728", "x": "#2ca02c"}
LBL = {"v": "velocity", "edm": "EDM", "x": "$x$-prediction"}

# ---------- signal fraction beta(t), and the non-Gaussian energy on noised images and on the sampler's states
beta = json.load(open(os.path.join(R, "beta.json"))); en = json.load(open(os.path.join(R, "energy.json")))["v"]
fig, ax = plt.subplots(1, 2, figsize=(6.75, 2.1))
for k, rows in beta.items():
    ax[0].plot([r["t"] for r in rows], [r["beta"] for r in rows], "o-", ms=2.5, lw=1.2, color=C[k], label=LBL[k])
ax[0].axvspan(0.1, 0.7, color="0.9", zorder=0); ax[0].axhline(1, color="0.5", lw=0.6, ls=":")
ax[0].set_xlabel("$t$ (0 = noise, 1 = data)"); ax[0].set_ylabel(r"$\beta(t)$"); ax[0].set_ylim(-0.05, 1.1)
ax[0].set_title(r"(a) signal fraction of $D_\theta-D_G$ (held-out)"); ax[0].legend(frameon=False, loc="lower right")
t = [r["t"] for r in en]
ax[1].semilogy(t, [r["real"] for r in en], "-", color="k", lw=1.2, label="noised test images")
ax[1].semilogy(t, [r["sampler"] for r in en], "--", color="#ff7f0e", lw=1.2, label="sampler's own states")
ax[1].set_xlabel("$t$"); ax[1].set_ylabel(r"$\mathbb{E}\|D_\theta-D_G\|^2$"); ax[1].set_title("(b) non-Gaussian energy, velocity model")
ax[1].legend(frameon=False, loc="lower center")
plt.tight_layout(); plt.savefig(os.path.join(F, "fig_beta.pdf")); plt.close()

# ---------- FD-LeNet and pixel std against the weight (velocity model, guidance on [0.1, 0.7], n = 1000)
out = os.path.join(R, "gg_v.json"); d = json.load(open(out))
key = lambda bad, w: config_key(bad, "v_weak", f"0.1:0.7:{w:g}" if w else "", 50, 1000, 0, "one")
curves = [("GG", "gauss", (0, 0.25, 0.5, 1), "#1f77b4", "o"), ("mean", "mean", (0, 0.25, 0.5), "#7f7f7f", "s"),
          ("AG (small net)", "net", (0, 0.25), "#9467bd", "^")]
plt.rcParams.update({"font.size": 6.5, "axes.titlesize": 6.5, "axes.labelsize": 6.5, "legend.fontsize": 5.5, "xtick.labelsize": 5.5, "ytick.labelsize": 5.5})
fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.8))
for lab, bad, ws, c, mk in curves:
    for i, q in enumerate(("fd", "pix_std")):
        ax[i].plot(ws, [d[key(bad, w)][q] for w in ws], mk + "-", ms=2.5, lw=1.0, color=c, label=lab)
ax[0].set_xlabel("guidance weight $w$"); ax[0].set_ylabel("FD-LeNet"); ax[0].set_title("(a) sample quality")
fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, handlelength=1.8, bbox_to_anchor=(0.5, 1.0))
ax[1].axhline(float(ml.load_mnist("train")[0].std()), color="k", lw=0.7, ls=":", label="training data")
ax[1].set_xlabel("guidance weight $w$"); ax[1].set_ylabel("pixel std"); ax[1].set_title("(b) spread of samples")
plt.tight_layout(rect=(0, 0, 1, 0.9)); plt.savefig(os.path.join(F, "fig_w.pdf")); plt.close()

# ---------- samples from the same initial noise
fig, ax = plt.subplots(1, 3, figsize=(6.75, 2.45))
for a, (lab, bad, w) in zip(ax, (("no guidance", "gauss", 0), ("mean guidance, $w=0.25$", "mean", 0.25), ("Gaussian guidance, $w=0.25$", "gauss", 0.25))):
    x = torch.load(part_files(out, key(bad, w))[0], weights_only=True)[:48].float().reshape(6, 8, 32, 32).permute(0, 2, 1, 3).reshape(192, 256)
    a.imshow(x, cmap="gray", vmin=-1, vmax=1, interpolation="nearest"); a.set_title(lab); a.axis("off")
plt.tight_layout(pad=0.3); plt.savefig(os.path.join(F, "fig_samples.pdf"), dpi=200, bbox_inches="tight", pad_inches=0.02); plt.close()
print("figures written to", F)
