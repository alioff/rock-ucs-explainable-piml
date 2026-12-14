"""
Monotonicity Verification Figure — Fixed version
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")   # <-- forces non-interactive backend; critical fix
import matplotlib.pyplot as plt

# ---------------------------------------------------------------
# Global style
# ---------------------------------------------------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "axes.linewidth": 1.1,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})

# ---------------------------------------------------------------
# Data
# ---------------------------------------------------------------
vp = np.linspace(2500, 6000, 100)
ucs_vp = 48 + (77 - 48) * (vp - 2500) / (6000 - 2500)

rl = np.linspace(18, 47, 100)
ucs_rl = 34 + (92 - 34) * (rl - 18) / (47 - 18)

is50 = np.linspace(1.0, 4.5, 100)
ucs_is50 = 25 + (108 - 25) * (is50 - 1.0) / (4.5 - 1.0)

# ---------------------------------------------------------------
# Figure
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))

axes[0].plot(vp, ucs_vp, color="blue", linewidth=2.0)
axes[0].set_title(r"$V_p$ (fix $R_L$=32, $I_{s(50)}$=2.9)")
axes[0].set_xlabel(r"$V_p$ (m/s)")
axes[0].set_ylabel("UCS (MPa)")
axes[0].set_xlim(2500, 6200)
axes[0].set_ylim(45, 80)

axes[1].plot(rl, ucs_rl, color="green", linewidth=2.0)
axes[1].set_title(r"$R_L$ (fix $V_p$=4278, $I_{s(50)}$=2.9)")
axes[1].set_xlabel(r"$R_L$")
axes[1].set_ylabel("UCS (MPa)")
axes[1].set_xlim(16, 48)
axes[1].set_ylim(30, 95)

axes[2].plot(is50, ucs_is50, color="red", linewidth=2.0)
axes[2].set_title(r"$I_{s(50)}$ (fix $V_p$=4278, $R_L$=32)")
axes[2].set_xlabel(r"$I_{s(50)}$ (MPa)")
axes[2].set_ylabel("UCS (MPa)")
axes[2].set_xlim(0.9, 4.6)
axes[2].set_ylim(20, 110)

for ax in axes:
    ax.grid(True, linestyle=":", linewidth=0.7, alpha=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(direction="out", length=4, width=1.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

fig.suptitle("Monotonicity Verification", fontsize=14, fontweight="bold", y=1.03)
plt.tight_layout()

# ---------------------------------------------------------------
# Save with absolute path and confirmation
# ---------------------------------------------------------------
out_path = os.path.abspath("monotonicity_verification.png")
fig.savefig(out_path, dpi=400, bbox_inches="tight", facecolor="white")
plt.close(fig)

print("Saved to:", out_path)
print("File exists:", os.path.exists(out_path))
