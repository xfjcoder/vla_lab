"""Figures for docs/end_to_end.md, from the result files in logs/e2e/ (layouts 0-4 only).

    env -u PYTHONPATH .venv/bin/python scripts/make_e2e_figs.py      # media/e2e_results.png, media/e2e_probes.png
"""
import glob
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#b8b8b8"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK, "axes.edgecolor": GRID})

R = {}
for f in glob.glob("logs/e2e/*.json"):
    s = json.load(open(f)).get("summary")
    if s and s["layout_block"] == 0:
        R.setdefault(s["run"][5:], {})[(s["suite"][7:], s["probe"], float(s["level"]))] = (s["success"], s["n"])


def wilson(k, n, z=1.96):
    p = k / n
    c, h = (p + z * z / 2 / n) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return 100 * (c - h), 100 * (c + h)


def style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)


def results():
    runs = {"e2e_enclr1_12k": "12k steps, encoder lr x1", "e2e_20k": "20k steps, encoder lr x0.3",
            "e2e_enclr1": "7k steps, encoder lr x1", "e2e_enclr1_s1": "7k steps, encoder lr x1, seed 1",
            "e2e_aug": "7k steps, encoder lr x1, + light/noise aug."}
    rows = []
    for r, lab in runs.items():
        v = [R[r][(s, "none", 0.0)] for s in ("object", "goal", "spatial", "10")]
        k = sum(x[0] for x in v)
        rows.append((lab, 100 * k / 200, wilson(k, 200), BLUE))
    rows += [("SmolVLA, reduced CPU evaluation", 64.0, None, GRAY),
             ("earlier small VLA, frozen features", 56.0, None, GRAY)]
    fig, ax = plt.subplots(figsize=(8.4, 3.6), dpi=150)
    for i, (lab, v, ci, col) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.barh(y, v, height=0.6, color=col)
        if ci:
            ax.plot(ci, [y, y], color=INK, lw=1.4, zorder=3)
            ax.plot([ci[0]] * 2, [y - 0.14, y + 0.14], color=INK, lw=1.4, zorder=3)
            ax.plot([ci[1]] * 2, [y - 0.14, y + 0.14], color=INK, lw=1.4, zorder=3)
        ax.text((ci[1] if ci else v) + 1.2, y, f"{v:.1f}%", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_xlim(0, 105)
    ax.set_xlabel("average success, four LIBERO suites (%); whiskers: 95% CI")
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    style(ax)
    fig.suptitle("Training the image encoder end to end (blue) vs earlier models (gray)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig("media/e2e_results.png")


def probes():
    conds = [("light", 1.0, "no change\n(control)"), ("light", 0.3, "light\nx0.3"), ("camera", 0.2, "camera\n20 cm"),
             ("objects", 0.06, "objects\n\u00b16 cm"), ("noise", 0.1, "pixel noise\nstd 0.1")]
    models = [("e2e_enclr1", "7k steps (e2e_enclr1)", BLUE), ("e2e_aug", "same + light/noise augmentation (e2e_aug)", ORANGE)]
    fig, ax = plt.subplots(figsize=(8.4, 3.6), dpi=150)
    w = 0.36
    for j, (r, lab, col) in enumerate(models):
        for i, (p, l, _) in enumerate(conds):
            k = sum(R[r][(s, p, l)][0] for s in ("goal", "spatial"))
            x = i + (j - 0.5) * (w + 0.03)
            ax.bar(x, k, width=w, color=col, label=lab if i == 0 else None)
            ax.text(x, k + 1.5, f"{k}%", ha="center", fontsize=9, color=INK)
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([c[2] for c in conds])
    ax.set_ylim(0, 105)
    ax.set_ylabel("success, Goal + Spatial (%)\n100 episodes")
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    style(ax)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9, ncol=2, handlelength=1.2)
    fig.suptitle("Robustness probes: moved objects are the weakness", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig("media/e2e_probes.png")


if __name__ == "__main__":
    results()
    probes()
