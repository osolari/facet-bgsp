"""E2a: certified two-component instance on which A-SUM and A-SQ disagree.

Instance: ``A = [[2, 1], [1, 2]]``, ``gamma = (1, 1)``, ``mu = (1, 1)``, ``m = 2``.
Every ``X`` in ``St(2, 2)`` equals ``X(theta) D`` with ``X(theta)`` a rotation
and ``D`` a diagonal sign matrix; both objectives are invariant under ``D`` and
under ``theta -> theta + pi/2`` (the instance is symmetric under the column
swap), so ``theta`` in ``[0, pi/2)`` covers the whole feasible set.

Certificate. Each column term is ``||A||_2``-Lipschitz in ``theta`` for A-SUM
and ``2||A||_2^2``-Lipschitz for A-SQ (soft thresholding is nonexpansive and
``||x(theta) - x(theta')|| <= |theta - theta'|``). On a uniform grid of spacing
``h`` the maximum over each cell is at most the larger endpoint value plus
``L h / 2``. Cells whose upper bound falls below the best grid value cannot
contain a maximiser; the surviving cells enclose the argmax set. The driver
reports both enclosures and their separation; double-precision evaluation
error (below 1e-14 here) is three orders of magnitude below every margin used.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from facet_bgsp.experiments._core import PAPER_ROOT, write_csv, write_numbers, write_provenance
from facet_bgsp.experiments._style import (
    METHOD_COLORS,
    METHOD_LABELS,
    PRINT_WIDTH,
    apply_style,
    full_spines,
)


def responses(a: np.ndarray, gamma: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Per-column thresholded norms ``r_j(theta)``, shape (2, T)."""
    c, s = np.cos(theta), np.sin(theta)
    cols = [np.stack([c, s]), np.stack([-s, c])]
    out = []
    for j, x in enumerate(cols):
        corr = a.T @ x
        thr = np.sign(corr) * np.maximum(np.abs(corr) - gamma[j], 0.0)
        out.append(np.linalg.norm(thr, axis=0))
    return np.array(out)


def enclosure(theta: np.ndarray, f: np.ndarray, lip: float, h: float) -> tuple[float, np.ndarray]:
    """Lower bound on the maximum and the boolean mask of cells that may hold a maximiser."""
    best = float(f.max())
    upper = np.maximum(f[:-1], f[1:]) + lip * h / 2.0
    return best, upper >= best


def run(cfg: dict, out: Path) -> dict:
    a = np.asarray(cfg["A"], dtype=float)
    gamma = np.asarray(cfg["gamma"], dtype=float)
    period = float(eval(cfg["period"], {"pi": np.pi}))
    n_grid = int(cfg["grid"])
    theta = np.linspace(0.0, period, n_grid + 1)
    h = period / n_grid
    r = responses(a, gamma, theta)
    f_sum, f_sq = r.sum(0), (r**2).sum(0)
    na = float(np.linalg.norm(a, 2))
    lip_sum, lip_sq = 2 * na, 4 * na**2
    best_sum, cells_sum = enclosure(theta, f_sum, lip_sum, h)
    best_sq, cells_sq = enclosure(theta, f_sq, lip_sq, h)
    left = theta[:-1]

    def hull(mask: np.ndarray) -> list[tuple[float, float]]:
        idx = np.flatnonzero(mask)
        groups = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
        return [(float(left[g[0]]), float(left[g[-1]] + h)) for g in groups if g.size]

    enc_sum, enc_sq = hull(cells_sum), hull(cells_sq)
    sep = min(
        min(abs(x - y), period - abs(x - y))
        for i1 in enc_sum
        for i2 in enc_sq
        for x in i1
        for y in i2
    )
    disjoint = not np.any(cells_sum & cells_sq)
    i_sum, i_sq = int(f_sum.argmax()), int(f_sq.argmax())
    exact = {
        "fsum_max": 2.0,
        "fsq_max": 11.0 - 6.0 * np.sqrt(2.0),
        "fsum_at_sqmax": 3.0 - np.sqrt(2.0),
        "fsq_at_summax": 2.0,
    }
    summary = {
        "grid": n_grid,
        "h": h,
        "lip_sum": lip_sum,
        "lip_sq": lip_sq,
        "theta_sum": float(theta[i_sum]),
        "theta_sq": float(theta[i_sq]),
        "fsum_max_grid": best_sum,
        "fsq_max_grid": best_sq,
        "fsum_upper": best_sum + lip_sum * h / 2,
        "fsq_upper": best_sq + lip_sq * h / 2,
        "fsum_at_theta_sq": float(f_sum[i_sq]),
        "fsq_at_theta_sum": float(f_sq[i_sum]),
        "enclosure_sum": enc_sum,
        "enclosure_sq": enc_sq,
        "separation": sep,
        "disjoint": disjoint,
        **{f"exact_{k}": v for k, v in exact.items()},
    }
    stride = max(1, n_grid // 2000)
    write_csv(
        out / "e2_certificate.csv",
        [
            {"theta": float(t), "r1": float(x), "r2": float(y), "f_sum": float(s), "f_sq": float(q)}
            for t, x, y, s, q in zip(
                theta[::stride],
                r[0, ::stride],
                r[1, ::stride],
                f_sum[::stride],
                f_sq[::stride],
                strict=True,
            )
        ],
    )
    write_provenance(out, cfg, summary=summary)
    write_numbers(
        out / "numbers.tex",
        {
            "CexGrid": f"{n_grid:,}".replace(",", "{,}"),
            "CexSep": f"{sep:.4f}",
            "CexSumRatio": f"{exact['fsum_at_sqmax'] / exact['fsum_max']:.3f}",
            "CexSqRatio": f"{exact['fsq_at_summax'] / exact['fsq_max']:.3f}",
            "CexEncSum": f"{max(b - a_ for a_, b in enc_sum):.1e}",
            "CexEncSq": f"{max(b - a_ for a_, b in enc_sq):.1e}",
        },
    )
    if cfg.get("figure", True):
        apply_style("print")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(PRINT_WIDTH, 2.2))
        ax = axes[0]
        ax.plot(theta, f_sum / best_sum, color=METHOD_COLORS["asum"], label=METHOD_LABELS["asum"])
        ax.plot(theta, f_sq / best_sq, color=METHOD_COLORS["asq"], label=METHOD_LABELS["asq"])
        for t, col in ((theta[i_sum], "asum"), (theta[i_sq], "asq")):
            ax.axvline(t, color=METHOD_COLORS[col], ls=":", lw=1.0)
        ax.set_xlabel(r"rotation angle $\theta$")
        ax.set_ylabel("objective / its maximum")
        ax.set_xticks([0, np.pi / 8, np.pi / 4, 3 * np.pi / 8, np.pi / 2])
        ax.set_xticklabels(["0", r"$\pi/8$", r"$\pi/4$", r"$3\pi/8$", r"$\pi/2$"])
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
        ax = axes[1]
        ax.plot(theta, r[0], color="black", label=r"$r_1$")
        ax.plot(theta, r[1], color="goldenrod", label=r"$r_2$")
        ax.set_xlabel(r"rotation angle $\theta$")
        ax.set_ylabel(r"$r_j=\|\mathcal{S}_1(A^\top x_j)\|_2$")
        ax.set_xticks([0, np.pi / 4, np.pi / 2])
        ax.set_xticklabels(["0", r"$\pi/4$", r"$\pi/2$"])
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
        for ax in axes:
            full_spines(ax)
        fig.tight_layout(w_pad=1.5)
        fig.savefig(out / "e2_certificate.png")
        plt.close(fig)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=str(PAPER_ROOT / "configs/e2_certificate.yaml"))
    ap.add_argument("--out", default=str(PAPER_ROOT / "runs/e2_certificate"))
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    s = run(cfg, Path(args.out))
    for k, v in s.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
