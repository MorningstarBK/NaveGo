"""Figures for the static-alignment study (reads docs/align_montecarlo.json).

Run from python/:  python docs/align_figures.py  -> docs/figures/f13_align_configs.png, f14_align_time.png
"""
import json
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from pynavego.earth import OMEGA_IE  # noqa: E402
from pynavego.sim import IMU_PRESETS, imu_errors_si  # noqa: E402

BLUE, ORANGE, GRAY, TEXT2 = "#257de0", "#f47230", "#9c9c9c", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRAY, "axes.labelcolor": "#191919",
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
                     "axes.spines.right": False})

d = json.load(open(os.path.join(HERE, "align_montecarlo.json")))
S, n = d["summary"], d["n"]

# --- Fig 13: yaw accuracy per configuration (IMU only, 300 s, industrial) ---
cases = ["Cố định", "Quay X", "Quay Y", "Z 6°/s", "Z 18°/s", "Quay Z", "Z 90°/s", "Z luân phiên ±360° (20 s)"]
labels = ["Cố định (không xoay)", "Quay trục X 36°/s", "Quay trục Y 36°/s", "Quay Z 6°/s", "Quay Z 18°/s",
          "Quay Z 36°/s", "Quay Z 90°/s", "Quay Z luân phiên ±360°"]
rms = [S[c]["yaw_rms"] for c in cases]
p95 = [S[c]["yaw_p95"] for c in cases]
crlb = [S[c]["yaw_sig"] for c in cases]
fig, ax = plt.subplots(figsize=(8, 4.6))
y = np.arange(len(cases))[::-1]
ax.barh(y + 0.18, rms, height=0.34, color=BLUE, label="RMS sai số hướng", zorder=2)
ax.barh(y - 0.18, p95, height=0.34, color=ORANGE, label="Phân vị 95%", zorder=2)
ax.scatter(crlb, y + 0.18, marker="|", s=220, color="#191919", zorder=3, label="Cận Cramér–Rao (σ dự báo)")
for yi, v, c in zip(y, rms, crlb):
    ax.text(max(v, c) * 1.1, yi + 0.18, f"{v:.1f}°", va="center", fontsize=8, color="#191919")
ax.set_yticks(y, labels)
ax.set_xscale("log")
ax.set_xlabel("sai số hướng (độ, thang log)")
ax.grid(axis="x", color="#e6e6e6", zorder=0)
ax.legend(fontsize=8, loc="lower right", frameon=False)
ax.set_title(f"Căn chỉnh tĩnh 300 s, IMU industrial, chỉ dùng IMU ({n} lần Monte Carlo)", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "figures", "f13_align_configs.png"), dpi=130)

# --- Fig 14: yaw accuracy vs alignment time, Z rotation, vs analytic bound ---
Ts = [60, 120, 300, 600]
keys = ["Z T=60 s", "Z T=120 s", "Quay Z", "Z T=600 s"]
e = imu_errors_si(IMU_PRESETS["industrial"])
lat = np.deg2rad(21.0285)
tt = np.linspace(40, 900, 200)
bound = np.rad2deg(e["arw"] / (OMEGA_IE * np.cos(lat) * np.sqrt(tt)))
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(tt, bound, color=GRAY, lw=2, label="Cận lý thuyết ARW/(Ω·cosφ·√T)")
ax.plot(Ts, [S[k]["yaw_rms"] for k in keys], "o-", color=BLUE, lw=2, ms=8, label="Quay Z 36°/s — MAP (Monte Carlo)")
ax.axhline(S["Cố định"]["yaw_rms"], color=ORANGE, lw=2, ls="--", label="Không xoay, 300 s")
ax.set_yscale("log")
ax.set_yticks([2, 3, 5, 10, 20, 50, 100], ["2", "3", "5", "10", "20", "50", "100"])
ax.minorticks_off()
ax.set_xlabel("thời gian căn chỉnh T (s)")
ax.set_ylabel("RMS sai số hướng (độ)")
ax.grid(color="#e6e6e6")
ax.legend(fontsize=8, frameon=False)
ax.set_title("Độ chính xác hướng theo thời gian đứng yên (IMU industrial, Hà Nội)", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "figures", "f14_align_time.png"), dpi=130)
print("saved f13, f14")
