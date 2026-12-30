"""Figure: coupled model against published measurements (Table 11, Fig. 11).

Reads data/validation_published.json, written by validate_published.py, and
writes figures/trt_fig_val.png.

    python src/validate_published.py
    python src/fig_val.py
"""
import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "figures", "trt_fig_val.png")

V = json.load(open(os.path.join(ROOT, "data", "validation_published.json")))
A, B, E = V["A"], V["B"], V["end_to_end"]

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 22,
    "axes.labelsize": 22, "axes.titlesize": 22,
    "legend.fontsize": 20, "xtick.labelsize": 18, "ytick.labelsize": 18,
    "axes.linewidth": 2.4, "axes.labelweight": "bold",
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": False, "ytick.right": False,
    "xtick.major.size": 10, "ytick.major.size": 10,
    "xtick.minor.size": 5.5, "ytick.minor.size": 5.5,
    "xtick.major.width": 2.4, "ytick.major.width": 2.4,
    "xtick.minor.width": 1.8, "ytick.minor.width": 1.8,
    "savefig.bbox": "standard",
})
BLU, RED, GRN, LBL = "#1f5fa9", "#c0272d", "#1b7a3e", "#7fb2e0"

fig, AX = plt.subplots(2, 2, figsize=(14.52, 12.80))
(axc, axd), (axa, axb) = AX


def tidy(ax):
    ax.xaxis.set_minor_locator(mpl.ticker.AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(mpl.ticker.AutoMinorLocator(2))
    for s in ax.spines.values():
        s.set_linewidth(2.4)


def letter(ax, s, x=0.035, y=0.988):
    ax.text(x, y, s, transform=ax.transAxes, ha="left", va="top",
            fontsize=26, fontweight="bold", zorder=12)


# (c) tumor-core rise against irradiance
Iref = 0.35
xs = np.linspace(0, 0.52, 50)
axc.plot(xs, A["nano_core"][1] / Iref * xs, "-", color=BLU, lw=3.2,
         label="Model, with gold")
axc.plot(xs, A["control_core"][1] / Iref * xs, "--", color=GRN, lw=3.2,
         label="Model, no gold")
mg = [(0.4, 4.5, 0.5), (0.6, 10.0, 1.5), (0.8, 14.0, 1.0)]
axc.errorbar([w / 0.6 * Iref for w, _, _ in mg], [v for _, v, _ in mg],
             yerr=[e for *_, e in mg], fmt="o", ms=14, mfc="none", mec=RED,
             mew=2.8, ecolor=RED, elinewidth=2.4, capsize=7, capthick=2.4,
             ls="none", label="Measured, with gold")
axc.errorbar([Iref], [3.0], yerr=[0.5], fmt="s", ms=14, mfc="none", mec=GRN,
             mew=2.8, ecolor=GRN, elinewidth=2.4, capsize=7, capthick=2.4,
             ls="none", label="Measured, no gold")
axc.set_xlabel("Irradiance (W cm$^{-2}$)")
axc.set_ylabel("Tumor-core rise (\u00b0C)")
axc.set_xlim(0, 0.52)
axc.set_ylim(0, 21)
tidy(axc)
axc.legend(loc="upper left", bbox_to_anchor=(0.145, 1.005), frameon=True,
           framealpha=1.0, edgecolor="none", facecolor="white",
           handlelength=2.0, handletextpad=0.6, labelspacing=0.42,
           borderpad=0.35).set_zorder(11)
letter(axc, "(c)", y=0.955)

# (d) enhancement of the radiation effect
vals = [E["model"]["SiHa"], E["model"]["ab10"], E["measured"]]
for i, (v, c) in enumerate(zip(vals, [BLU, LBL, RED])):
    axd.plot([i, i], [1.0, v], "-", color="#9a9a9a", lw=3.2, zorder=1,
             solid_capstyle="butt")
    axd.plot([i], [v], "o", ms=23, mfc=c, mec="black", mew=2.4, zorder=3)
    axd.text(i, v + 0.032, f"{v:.2f}", ha="center", va="bottom",
             fontsize=22, fontweight="bold")
axd.axhline(1.0, ls=":", color="black", lw=2.6, zorder=2)
axd.text(1.0, 1.062, "No enhancement", ha="center", va="bottom", fontsize=20)
axd.set_xlim(-0.62, 2.62)
axd.set_ylim(0.97, 1.70)
axd.set_xticks(range(3))
axd.set_xticklabels(["Model\nSiHa", "Model\n\u03b1/\u03b2 = 10 Gy",
                     "Measured\nin vivo"])
axd.xaxis.set_minor_locator(mpl.ticker.NullLocator())
axd.yaxis.set_minor_locator(mpl.ticker.AutoMinorLocator(2))
axd.tick_params(axis="x", length=0)
for s in axd.spines.values():
    s.set_linewidth(2.4)
axd.set_ylabel("Radiation enhancement")
letter(axd, "(d)", y=0.955)

# (a) model against measurement, the seven temperature rises
pts = [("Control, no gold", 3.0, 0.5, A["control_core"][1], BLU, "s"),
       ("Core, with gold", 10.0, 1.5, A["nano_core"][1], BLU, "o"),
       ("Base, with gold", 8.0, 0.5, A["nano_base"][1], BLU, "^"),
       ("Whole tumor (MR)", 11.0, 0.0, A["whole_tumour"][1], BLU, "D"),
       ("Periphery (MR)", 15.0, 0.0, A["periphery"][1], BLU, "v"),
       ("Tissue, 808 nm", B["808"][0], 0.0, B["808"][1], GRN, "P"),
       ("Tissue, 1064 nm", B["1064"][0], 0.0, B["1064"][1], GRN, "X")]
axa.plot([0, 36], [0, 36], "-", color="black", lw=2.6, zorder=1)
for lab, m, e, mod, c, mk in pts:
    axa.errorbar([m], [mod], xerr=[e] if e else None, fmt=mk, ms=15,
                 mfc="none", mec=c, mew=2.8, ecolor=c, elinewidth=2.4,
                 capsize=6, capthick=2.4, ls="none", label=lab, zorder=3)
axa.set_xlabel("Measured rise (\u00b0C)")
axa.set_ylabel("Model rise (\u00b0C)")
axa.set_xlim(0, 36)
axa.set_ylim(0, 36)
tidy(axa)
axa.legend(loc="upper left", bbox_to_anchor=(0.028, 0.905), frameon=True,
           framealpha=1.0, edgecolor="none", facecolor="white", fontsize=15,
           handlelength=1.0, handletextpad=0.7, labelspacing=0.44,
           borderpad=0.35, numpoints=1, markerscale=0.90).set_zorder(11)
letter(axa, "(a)")

# (b) surface rise without gold at the two wavelengths
x, w = np.arange(2), 0.34
meas = [B["808"][0], B["1064"][0]]
model = [B["808"][1], B["1064"][1]]
axb.bar(x - w / 2, meas, w, color=RED, edgecolor="black", lw=2.2,
        label="Measured")
axb.bar(x + w / 2, model, w, color=BLU, edgecolor="black", lw=2.2,
        label="Model")
for xi, v in list(zip(x - w / 2, meas)) + list(zip(x + w / 2, model)):
    axb.text(xi, v + 0.7, f"{v:.0f}", ha="center", va="bottom",
             fontsize=22, fontweight="bold")
axb.set_xticks(x)
axb.set_xticklabels(["808 nm", "1064 nm"])
axb.set_ylabel("Surface rise, no gold (\u00b0C)")
axb.set_ylim(0, 45)
axb.xaxis.set_minor_locator(mpl.ticker.NullLocator())
axb.yaxis.set_minor_locator(mpl.ticker.AutoMinorLocator(2))
axb.tick_params(axis="x", length=0)
for s in axb.spines.values():
    s.set_linewidth(2.4)
axb.legend(loc="upper right", frameon=True, framealpha=1.0, edgecolor="none",
           facecolor="white", handlelength=1.4, labelspacing=0.42,
           borderpad=0.35).set_zorder(11)
letter(axb, "(b)", y=0.955)

fig.subplots_adjust(left=0.085, right=0.988, top=0.988, bottom=0.075,
                    wspace=0.235, hspace=0.195)
os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
fig.savefig(OUT, dpi=300)
print("wrote", OUT)
