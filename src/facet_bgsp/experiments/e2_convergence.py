"""E2b: finite length of A-FULL and A-SAFE, sigma_min along A-FULL, A-SAFE steps.

Three settings:
  * ``single``   m = 1 planted instances (Corollary cor:c-single, A-FULL);
  * ``block``    m = 3 planted instances, both objectives, both algorithms
                 (Theorems thm:c-full-convergence and thm:c-safe-convergence);
  * ``deadlimit`` the certified instance of E2a for A-SQ, whose global
                 maximiser has a dead component, so Assumption ass:c-fullrank
                 fails at that limit while A-SAFE needs no assumption.
Reported per run: final objective gap, total path length, tail path length
(after half the budget), minimum sigma_min(V(X_k)) for A-FULL, minimum
accepted step t_k for A-SAFE against the lower bound of Theorem thm:c-safe-ascent.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from facet_bgsp.experiments._core import (
    PAPER_ROOT,
    objective,
    planted,
    random_stiefel,
    run_afull,
    run_asafe,
    write_csv,
    write_numbers,
    write_provenance,
)
from facet_bgsp.experiments._style import (
    METHOD_COLORS,
    METHOD_LABELS,
    PRINT_WIDTH,
    apply_style,
    decade_ticks,
    full_spines,
)


def scales(a: np.ndarray, kind: str, m: int, mu: float = 1.0) -> tuple[float, float]:
    """(L0, G): natural step scale and the bound G >= sup ||V||_F of Lemma lem:c-convexity(d)."""
    na = float(np.linalg.norm(a, 2))
    if kind == "sum":
        return na * mu, na * np.sqrt(m) * mu
    return 2 * na**2 * mu**2, 2 * na**2 * np.sqrt(m) * mu**2


def step_lower_bound(g: float, t0: float, beta: float, sigma: float) -> float:
    kappa = 0.5 * np.sqrt(1 + t0**2 * g**2)
    return float(min(t0, beta * (1 - sigma) / (kappa * g)))


def summarise(run, f_ref: float, budget: int) -> dict:
    pl = run.path_length()
    half = len(pl) // 2
    return {
        "gap": float(f_ref - run.values[-1]),
        "path_length": float(pl[-1]) if pl.size else 0.0,
        "tail_length": float(pl[-1] - pl[half]) if pl.size else 0.0,
        "monotone": bool(np.all(np.diff(run.values) >= -1e-12)),
        "iterations": len(run.values) - 1,
    }


def run(cfg: dict, out: Path) -> dict:
    rows: list[dict] = []
    traces: dict[str, dict] = {}
    asafe = cfg["asafe"]
    for setting in cfg["settings"]:
        name = setting["name"]
        for rep in range(int(setting["replicates"])):
            rng = np.random.default_rng([int(cfg["seed"]), cfg["settings"].index(setting), rep])
            if name == "deadlimit":
                a = np.array([[2.0, 1.0], [1.0, 2.0]])
                m = 2
            else:
                m = int(setting["m"])
                a, _, _ = planted(
                    setting["p"],
                    setting["n"],
                    m,
                    setting["k"],
                    setting["sv"][:m],
                    setting["noise"],
                    rng,
                )
            x0 = random_stiefel(a.shape[0], m, rng)
            for kind in setting["objectives"]:
                obj = objective(a, kind, setting["gamma"])
                budget = int(setting["iterations"])
                l0, g_bound = scales(a, kind, m)
                t0 = asafe["t0_scale"] / l0
                runs = {
                    "afull": run_afull(obj, x0, budget),
                    "asafe": run_asafe(
                        obj,
                        x0,
                        int(asafe["iterations"]),
                        t0=t0,
                        beta=asafe["beta"],
                        sigma=asafe["sigma"],
                        grad_tol=asafe["grad_tol"] * g_bound,
                    ),
                }
                f_ref = max(max(r.values) for r in runs.values())
                if name == "deadlimit":
                    f_ref = 11 - 6 * np.sqrt(2) if kind == "sq" else 2.0
                tlow = step_lower_bound(g_bound, t0, asafe["beta"], asafe["sigma"])
                for alg, r in runs.items():
                    row = {"setting": name, "rep": rep, "objective": kind, "algorithm": alg, "m": m}
                    row.update(summarise(r, f_ref, budget))
                    row["min_sigma"] = float(min(r.sigma_min)) if r.sigma_min else None
                    row["final_sigma"] = float(r.sigma_min[-1]) if r.sigma_min else None
                    row["rank_events"] = r.rank_events
                    row["min_step"] = float(min(r.steps)) if r.steps else None
                    row["step_bound"] = tlow if alg == "asafe" else None
                    if alg == "asafe":
                        # a step below the bound is a theorem violation only if the Armijo
                        # decrement at the bound exceeds the floating-point resolution of F
                        res = [1e3 * np.finfo(float).eps * max(1.0, abs(f)) for f in r.values[:-1]]
                        row["violations"] = int(
                            sum(
                                t < tlow and asafe["sigma"] * tlow * gn**2 > rv
                                for t, gn, rv in zip(r.steps, r.grad_norms, res, strict=False)
                            )
                        )
                        row["below_bound_at_resolution"] = (
                            int(sum(t < tlow for t in r.steps)) - row["violations"]
                        )
                    else:
                        row["violations"] = None
                        row["below_bound_at_resolution"] = None
                    rows.append(row)
                    if rep == 0:
                        traces[f"{name}/{kind}/{alg}"] = {
                            "gap": np.maximum(f_ref - np.asarray(r.values), 1e-16),
                            "length": r.path_length(),
                            "sigma": np.asarray(r.sigma_min),
                        }
    write_csv(out / "e2_convergence.csv", rows)
    write_provenance(out, cfg, runs=len(rows))

    def agg(setting: str, alg: str, key: str, fn=np.max, objective_: str | None = None) -> float:
        vals = [
            r[key]
            for r in rows
            if r["setting"] == setting
            and r["algorithm"] == alg
            and (objective_ is None or r["objective"] == objective_)
            and r[key] is not None
        ]
        return float(fn(vals))

    nonmono = sum(not r["monotone"] for r in rows)
    macros = {
        "ConvRuns": str(len(rows)),
        "ConvNonMonotone": str(nonmono),
        "ConvBlockPathMax": f"{max(agg('block', 'afull', 'path_length'), agg('block', 'asafe', 'path_length')):.1f}",
        "ConvSafeItersMax": str(
            int(max(r["iterations"] for r in rows if r["algorithm"] == "asafe"))
        ),
        "ConvBlockMinSigma": f"{agg('block', 'afull', 'min_sigma', np.min):.2f}",
        "ConvDeadFullSigma": f"{agg('deadlimit', 'afull', 'final_sigma', np.median, 'sq'):.1e}",
        "ConvDeadGapMax": f"{max(abs(r['gap']) for r in rows if r['setting'] == 'deadlimit'):.0e}",
        "ConvDeadRuns": str(sum(r["setting"] == "deadlimit" for r in rows) // 2),
        "ConvStepViolations": str(sum(r["violations"] for r in rows if r["algorithm"] == "asafe")),
        "ConvStepResolution": str(
            sum(r["below_bound_at_resolution"] for r in rows if r["algorithm"] == "asafe")
        ),
    }
    write_numbers(out / "numbers.tex", macros)
    if cfg.get("figure", True):
        apply_style("print")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D

        fig, axes = plt.subplots(1, 3, figsize=(PRINT_WIDTH, 2.2))
        for alg in ("afull", "asafe"):
            tr = traces["block/sq/" + alg]
            axes[0].semilogy(tr["gap"], color=METHOD_COLORS[alg])
            tr2 = traces["block/sum/" + alg]
            axes[0].semilogy(tr2["gap"], color=METHOD_COLORS[alg], ls="--")
            axes[1].plot(tr["length"], color=METHOD_COLORS[alg])
            axes[1].plot(tr2["length"], color=METHOD_COLORS[alg], ls="--")
        axes[0].set_xlabel("iteration $k$")
        axes[0].set_ylabel(r"$F_{\mathrm{best}}-F(X_k)$")
        axes[0].set_title("three components")
        axes[1].set_xlabel("iteration $k$")
        axes[1].set_ylabel(r"$\sum_{i<k}\|X_{i+1}-X_i\|_F$")
        axes[1].set_title("path length, three components")
        tr = traces["deadlimit/sq/afull"]
        trs = traces["deadlimit/sq/asafe"]
        axes[2].semilogy(np.maximum(tr["sigma"], 1e-17), color="goldenrod", ls=":")
        axes[2].semilogy(tr["gap"], color=METHOD_COLORS["afull"])
        axes[2].semilogy(trs["gap"], color=METHOD_COLORS["asafe"])
        axes[2].text(
            116,
            1.0,
            "dotted: " + r"$\sigma_{\min}(V(X_k))=0$",
            color="goldenrod",
            ha="right",
            va="top",
            fontsize=7.5,
        )
        axes[2].set_ylim(5e-18, 10)
        axes[2].set_xlim(0, 120)
        axes[2].set_xlabel("iteration $k$")
        axes[2].set_ylabel(r"$F_{\max}-F(X_k)$")
        axes[2].set_title("two-component instance, A-SQ")
        decade_ticks(axes[0])
        decade_ticks(axes[2])
        for ax in axes:
            full_spines(ax)
        handles = [
            Line2D([], [], color=METHOD_COLORS["afull"], label=METHOD_LABELS["afull"]),
            Line2D([], [], color=METHOD_COLORS["asafe"], label=METHOD_LABELS["asafe"]),
            Line2D([], [], color="black", label="A-SQ"),
            Line2D([], [], color="black", ls="--", label="A-SUM"),
        ]
        fig.tight_layout(w_pad=0.8)
        fig.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.97),
            ncol=4,
            frameon=False,
            columnspacing=1.2,
        )
        fig.savefig(out / "e2_convergence.png")
        plt.close(fig)
    return macros


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=str(PAPER_ROOT / "configs/e2_convergence.yaml"))
    ap.add_argument("--out", default=str(PAPER_ROOT / "runs/e2_convergence"))
    args = ap.parse_args()
    for k, v in run(yaml.safe_load(Path(args.config).read_text()), Path(args.out)).items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
