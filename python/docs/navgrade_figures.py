"""Figures for docs/navgrade.md from navgrade_mc.json and navgrade_budget.json."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
NMI = 1852.0
mc = json.load(open(os.path.join(HERE, "navgrade_mc.json")))
cases = sorted({d["case"] for d in mc}, key=lambda c: [d["case"] for d in mc].index(c))
LAB = {"nav_marine:dual:4": "nav_marine, quay 2 trục, căn chỉnh 4 h",
       "nav_high:dual:4": "nav_high, quay 2 trục, căn chỉnh 4 h",
       "nav_high:dual:1": "nav_high, quay 2 trục, căn chỉnh 1 h",
       "nav:dual:4": "nav (chuẩn), quay 2 trục, căn chỉnh 4 h",
       "nav_high:single:4": "nav_high, quay 1 trục, căn chỉnh 4 h",
       "nav_high:none:4": "nav_high, không quay, căn chỉnh 4 h"}
COL = {"nav_marine:dual:4": "#1b7837", "nav_high:dual:4": "#2166ac", "nav_high:dual:1": "#67a9cf",
       "nav:dual:4": "#8c510a", "nav_high:single:4": "#d6604d", "nav_high:none:4": "#b2182b"}

# 1. horizontal error vs time (all runs, per case panel)
order = [c for c in LAB if c in cases]
fig, axs = plt.subplots(2, 3, figsize=(14, 7.5), sharex=True)
for ax, c in zip(axs.ravel(), order):
    runs = [d for d in mc if d["case"] == c]
    for d in runs:
        ax.plot(d["t_h"], np.array(d["horiz"]) / NMI, color=COL[c], alpha=0.45, lw=1)
    s = np.array(runs[0]["sigma"]) / NMI
    ax.plot(runs[0]["t_h"], 2.45 / np.sqrt(2) * s, "k--", lw=1, label="bán kính 95 % (lọc)")
    ax.axhline(1.0, color="r", lw=1, label="1 NM")
    f = np.array([d["final"] for d in runs]) / NMI
    ax.set_title(f"{LAB[c]}\n24 h: trung vị {np.median(f):.2f} NM, max {f.max():.2f} NM", fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_ylim(0, max(2.0, 1.1 * max(max(d["horiz"]) for d in runs) / NMI))
for ax in axs[1]:
    ax.set_xlabel("thời gian từ khi mất GNSS (h)")
for ax in axs[:, 0]:
    ax.set_ylabel("sai số ngang (NM)")
axs[0, 0].legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "navgrade_mc.png"), dpi=110)

# 2. error budget
bpath = os.path.join(HERE, "navgrade_budget.json")
if os.path.exists(bpath):
    bud = json.load(open(bpath))
    keys = [k for k in LAB if k in bud]
    fig, axs = plt.subplots(1, len(keys), figsize=(6.5 * len(keys), 5), squeeze=False)
    for ax, k in zip(axs[0], keys):
        parts = bud[k]["parts"]
        names = sorted(parts, key=lambda n: parts[n][-1])
        vals = [parts[n][-1] for n in names]
        ax.barh(range(len(names)), vals, color="#4393c3")
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=8)
        ax.set_xlabel("σ ngang sau 24 h (m)")
        ax.set_title(f"{LAB[k]}\ntổng σ (DRMS) = {bud[k]['total'][-1]:.0f} m", fontsize=9)
        ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "navgrade_budget.png"), dpi=110)
print("ok")
