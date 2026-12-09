"""E1: do the three corrections change the estimate on real and planted data?

For each data set and each total cardinality the driver compares
  * the two models, A-SUM and A-SQ (selection by A-SAFE from the same
    deterministic SVD start, threshold tuned to the same total cardinality);
  * the two post-processing rules on the same selected pattern: the exact
    mask-first refit (``facet.refit.refit_block``) and the published rule that
    normalises the unmasked columns of A^T X and only then masks them.
Data: Pitprops through the exact factor A = R^{1/2} (Jeffers 1967), a planted
grid (support overlap x noise), and, if its preprocessed cache is present,
Zheng et al. (2017) FACS-sorted PBMCs (cells x 2000 HVGs; cache built by
``python -m facet.datasets.zheng_facs``, path ``zheng.cache`` in the config) through the exact
Gram reduction A -> R with R^T R = A^T A (Lemma lem:gram-reduction).
Metrics are label-free: projector distance between loading spans, support
Jaccard, Shen--Huang CPEV, loading-norm violation, refit objective gap.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml
from facet.diagnostics import align_components
from facet.refit import refit_block

from facet_bgsp.experiments._core import (
    PAPER_ROOT,
    cpev,
    objective,
    planted,
    polar,
    projector_distance,
    run_asafe,
    support_f1,
    supports_signs,
    write_csv,
    write_numbers,
    write_provenance,
)
from facet_bgsp.experiments._pitprops import pitprops_correlation
from facet_bgsp.experiments._style import METHOD_COLORS, PRINT_WIDTH, apply_style, full_spines

ZHENG_DEFAULT = "data/zheng_facs/_cache_zheng_facs_preprocessed.npz"


def zheng_cache(cfg: dict) -> Path:
    """Preprocessed Zheng FACS cache, relative to the paper root unless absolute."""
    path = Path((cfg.get("zheng") or {}).get("cache", ZHENG_DEFAULT))
    return path if path.is_absolute() else PAPER_ROOT / path


def svd_start(a: np.ndarray, m: int) -> np.ndarray:
    return np.linalg.svd(a, full_matrices=False)[0][:, :m]


def select(
    a: np.ndarray, kind: str, gamma: float, x0: np.ndarray, iters: int
) -> tuple[np.ndarray, np.ndarray]:
    obj = objective(a, kind, gamma)
    na = float(np.linalg.norm(a, 2))
    l0 = na if kind == "sum" else 2 * na**2
    g = na * np.sqrt(x0.shape[1]) if kind == "sum" else 2 * na**2 * np.sqrt(x0.shape[1])
    r = run_asafe(obj, x0, iters, t0=1.0 / l0, grad_tol=1e-8 * g)
    return r.final, supports_signs(obj, r.final) != 0


def match_cardinality(a, kind, target, x0, iters, steps=22):
    hi = float(np.max(np.abs(a.T @ x0))) * 1.01
    lo = 0.0
    best = None
    for _ in range(steps):
        g = 0.5 * (lo + hi)
        x, pat = select(a, kind, g, x0, iters)
        card = int(pat.sum())
        if best is None or abs(card - target) < abs(best[2] - target):
            best = (g, (x, pat), card)
        if card == target:
            break
        if card > target:
            lo = g
        else:
            hi = g
    return best


def published_refit(
    a: np.ndarray, pattern: np.ndarray, x0: np.ndarray, iters: int = 2000, tol: float = 1e-12
):
    """Normalise the unmasked columns of A^T X, then mask; X <- Polar(A Z)."""
    x = x0.copy()
    for _ in range(iters):
        c = a.T @ x
        z = pattern * (c / np.maximum(np.linalg.norm(c, axis=0), 1e-300))
        xn = polar(a @ z)[0]
        if np.linalg.norm(xn - x) < tol:
            x = xn
            break
        x = xn
    c = a.T @ x
    z = pattern * (c / np.maximum(np.linalg.norm(c, axis=0), 1e-300))
    return x, z


def refit_value(a: np.ndarray, pattern: np.ndarray, x: np.ndarray) -> float:
    """Best restricted refit objective for fixed scores: sum_j ||M_j A^T x_j||."""
    return float(np.sum(np.linalg.norm(pattern * (a.T @ x), axis=0)))


def compare(a, sigma, pattern, x_sel):
    """Exact mask-first refit vs the published post-processing on one pattern."""
    active = pattern.any(axis=0)
    pat = pattern[:, active]
    xs = x_sel[:, active]
    ex = refit_block(a, pat, init_scores=xs, max_iterations=5000)
    xp, zp = published_refit(a, pat, xs)
    norms = np.linalg.norm(zp, axis=0)
    zpn = zp / np.maximum(norms, 1e-300)
    return {
        "active": int(active.sum()),
        "pub_min_norm": float(norms.min()),
        "pub_mean_norm": float(norms.mean()),
        "pub_objective_gap": float((ex.objective - refit_value(a, pat, xp)) / ex.objective),
        "pub_vs_exact": projector_distance(ex.loadings, zpn),
        "cpev_exact": cpev(sigma, ex.loadings),
        "cpev_pub": cpev(sigma, zpn),
    }, ex


def compare_models(a, sigma, m, target, iters, truth=None):
    x0 = svd_start(a, m)
    out = {}
    exs = {}
    for kind in ("sum", "sq"):
        g, (x, pat), card = match_cardinality(a, kind, target, x0, iters)
        res, ex = compare(a, sigma, pat, x)
        out[kind] = {"gamma": g, "card": card, "pattern": pat, **res}
        exs[kind] = ex
        if truth is not None:
            est = np.zeros_like(truth)
            est[:, pat.any(axis=0)] = ex.loadings
            aligned, _perm, _ = align_components(truth, est)
            out[kind]["f1"] = float(
                np.mean([support_f1(truth[:, j], aligned[:, j]) for j in range(m)])
            )
            out[kind]["err_truth"] = projector_distance(truth, ex.loadings)
    ps, pq = out["sum"]["pattern"], out["sq"]["pattern"]
    jac = float((ps & pq).sum() / max(1, (ps | pq).sum()))
    dist = (
        projector_distance(exs["sum"].loadings, exs["sq"].loadings)
        if exs["sum"].loadings.shape == exs["sq"].loadings.shape
        else float("nan")
    )
    return out, jac, dist


def run_part(cfg: dict, out: Path, part: str) -> list[dict]:
    """Compute one part (``pitprops``, ``planted`` or ``zheng:<cardinality>``) and cache it."""
    rows: list[dict] = []
    iters = int(cfg["iterations"])
    if part == "pitprops":
        pc = cfg["pitprops"]
        r = pitprops_correlation()
        w, v = np.linalg.eigh(r)
        a_pp = v @ np.diag(np.sqrt(np.maximum(w, 0))) @ v.T
        for target in pc["cardinalities"]:
            res, jac, dist = compare_models(a_pp, r, pc["m"], target, iters)
            for kind, d in res.items():
                rows.append(
                    {
                        "data": "pitprops",
                        "target": target,
                        "model": kind,
                        "jaccard": jac,
                        "model_dist": dist,
                        **{k: val for k, val in d.items() if k != "pattern"},
                    }
                )
    elif part == "planted":
        gc = cfg["planted"]
        for ov in gc["overlap"]:
            for noise in gc["noise"]:
                for rep in range(int(gc["replicates"])):
                    rng = np.random.default_rng([int(cfg["seed"]), ov, int(100 * noise), rep])
                    a, _u, vt = planted(
                        gc["p"], gc["n"], gc["m"], gc["k"], gc["sv"], noise, rng, overlap=ov
                    )
                    sigma = a.T @ a
                    res, jac, dist = compare_models(
                        a, sigma, gc["m"], gc["m"] * gc["k"], iters, truth=vt
                    )
                    for kind, d in res.items():
                        rows.append(
                            {
                                "data": "planted",
                                "overlap": ov,
                                "noise": noise,
                                "rep": rep,
                                "model": kind,
                                "jaccard": jac,
                                "model_dist": dist,
                                **{k: val for k, val in d.items() if k != "pattern"},
                            }
                        )
    elif part.startswith("zheng:"):
        zc = cfg["zheng"]
        target = int(part.split(":")[1])
        d = np.load(zheng_cache(cfg), allow_pickle=True)
        e = np.asarray(d["expression"], float)
        e -= e.mean(axis=0)
        rfac = np.linalg.qr(e, mode="r")
        sigma = rfac.T @ rfac
        res, jac, dist = compare_models(rfac, sigma, zc["m"], target, iters)
        for kind, dd in res.items():
            rows.append(
                {
                    "data": "zheng_facs",
                    "target": target,
                    "model": kind,
                    "jaccard": jac,
                    "model_dist": dist,
                    **{k: val for k, val in dd.items() if k != "pattern"},
                }
            )
    else:
        raise ValueError(part)
    write_csv(out / "parts" / f"{part.replace(':', '_')}.csv", rows)
    return rows


def parts(cfg: dict) -> list[str]:
    names = ["pitprops", "planted"]
    if cfg.get("zheng") and zheng_cache(cfg).exists():
        names += [f"zheng:{c}" for c in cfg["zheng"]["cardinalities"]]
    return names


def run(cfg: dict, out: Path) -> dict:
    """Run every missing part, then combine (CSV, provenance, numbers, figure)."""
    import pandas as pd

    rows: list[dict] = []
    for part in parts(cfg):
        f = out / "parts" / f"{part.replace(':', '_')}.csv"
        if not f.exists():
            run_part(cfg, out, part)
        rows += [
            {k: v for k, v in r.items() if not (isinstance(v, float) and np.isnan(v))}
            for r in pd.read_csv(f).to_dict("records")
        ]
    zheng_used = any(r["data"] == "zheng_facs" for r in rows)
    write_csv(out / "e1_corrections.csv", rows)
    write_provenance(out, cfg, rows=len(rows), zheng_used=zheng_used)

    def pick(data, key, model=None, fn=np.median):
        vals = [
            r[key]
            for r in rows
            if r["data"] == data
            and (model is None or r["model"] == model)
            and r.get(key) is not None
            and np.isfinite(r[key])
        ]
        return float(fn(vals)) if vals else float("nan")

    macros = {
        "EPitDistMax": f"{pick('pitprops', 'model_dist', fn=np.max):.2f}",
        "EPitJacMin": f"{pick('pitprops', 'jaccard', fn=np.min):.2f}",
        "EPitNormMin": f"{pick('pitprops', 'pub_min_norm', fn=np.min):.2f}",
        "EPitPubDistMax": f"{pick('pitprops', 'pub_vs_exact', fn=np.max):.2f}",
        "EPlantDistMed": f"{pick('planted', 'model_dist'):.2f}",
        "EPlantJacMed": f"{pick('planted', 'jaccard'):.2f}",
        "EPlantFOneSum": f"{pick('planted', 'f1', 'sum'):.3f}",
        "EPlantFOneSq": f"{pick('planted', 'f1', 'sq'):.3f}",
        "EPlantNormMed": f"{pick('planted', 'pub_min_norm'):.2f}",
        "EPlantPubGapMed": f"{100 * pick('planted', 'pub_objective_gap'):.2f}",
        "EPlantDistHigh": f"{np.median(_high_noise_dists(rows)):.2f}",
        "EPitCpevGapMax": f"{_cpev_gap_max(rows, 'pitprops'):.1f}",
        "EPubObjGapMax": f"{max(abs(r['pub_objective_gap']) for r in rows):.1e}",
    }
    if zheng_used:
        macros.update(
            {
                "EZhDistMed": f"{pick('zheng_facs', 'model_dist'):.2f}",
                "EZhJacMed": f"{pick('zheng_facs', 'jaccard'):.2f}",
                "EZhNormMin": f"{pick('zheng_facs', 'pub_min_norm', fn=np.min):.2f}",
                "EZhPubDistMax": f"{pick('zheng_facs', 'pub_vs_exact', fn=np.max):.2f}",
                "EZhCpevGapMax": f"{_cpev_gap_max(rows, 'zheng_facs'):.2f}",
                "EZhNormSqMin": f"{pick('zheng_facs', 'pub_min_norm', fn=np.min) ** 2:.2f}",
            }
        )
    write_numbers(out / "numbers.tex", macros)
    if cfg.get("figure", True):
        apply_style("print")
        import matplotlib.pyplot as plt

        panels = ["pitprops", "planted"] + (["zheng_facs"] if zheng_used else [])
        fig, axes = plt.subplots(1, len(panels), figsize=(PRINT_WIDTH, 2.25))
        titles = {
            "pitprops": r"Pitprops, $m=6$",
            "planted": r"planted, $m=3$",
            "zheng_facs": r"Zheng FACS, $m=5$",
        }
        for ax, data in zip(axes, panels, strict=True):
            sub = [r for r in rows if r["data"] == data and r["model"] == "sq"]
            if data == "planted":
                xs = [r["noise"] + 0.03 * r["overlap"] for r in sub]
                ax.set_xlabel(r"noise level $\sigma$ (offset by overlap)")
            else:
                xs = [r["card"] for r in sub]
                ax.set_xlabel("total cardinality")
            ax.scatter(
                xs,
                [r["model_dist"] for r in sub],
                s=9,
                color=METHOD_COLORS["asum"],
                label="A-SUM vs A-SQ (refit spans)",
            )
            ax.scatter(
                xs,
                [1 - r["jaccard"] for r in sub],
                s=9,
                marker="x",
                linewidths=0.8,
                color="black",
                label="1 $-$ support Jaccard",
            )
            ax.scatter(
                xs,
                [r["pub_vs_exact"] for r in sub],
                s=9,
                marker="^",
                color=METHOD_COLORS["published"],
                label="published vs mask-first",
            )
            ax.scatter(
                xs,
                [1 - r["pub_min_norm"] for r in sub],
                s=8,
                marker="s",
                color=METHOD_COLORS["asq"],
                label=r"$1-\min_j\|z_j\|$ (published)",
            )
            ax.set_ylim(-0.03, max(1.03, 1.05 * max(r["model_dist"] for r in sub)))
            ax.set_title(titles[data])
            full_spines(ax)
        axes[0].set_ylabel("distance")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.tight_layout(w_pad=0.6)
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.97),
            ncol=4,
            frameon=False,
            handletextpad=0.2,
            columnspacing=1.0,
        )
        fig.savefig(out / "e1_corrections.png")
        plt.close(fig)
    return macros


def _cpev_gap_max(rows: list[dict], data: str) -> float:
    """Largest CPEV difference between A-SUM and A-SQ (exact refit) at a matched
    cardinality, in percentage points."""
    by: dict[float, dict[str, float]] = {}
    for r in rows:
        if r["data"] == data and r.get("cpev_exact") is not None:
            by.setdefault(r["target"], {})[r["model"]] = r["cpev_exact"]
    gaps = [abs(v["sum"] - v["sq"]) for v in by.values() if {"sum", "sq"} <= v.keys()]
    return 100 * max(gaps) if gaps else float("nan")


def _high_noise_dists(rows: list[dict]) -> list[float]:
    """Projector distances between the model spans in the planted setting with the
    largest noise level and overlapping supports."""
    planted = [r for r in rows if r["data"] == "planted"]
    top = max(r["noise"] for r in planted)
    return [r["model_dist"] for r in planted if r["noise"] == top and r["overlap"] > 0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=str(PAPER_ROOT / "configs/e1_corrections.yaml"))
    ap.add_argument("--out", default=str(PAPER_ROOT / "runs/e1_corrections"))
    ap.add_argument("--part", default=None, help="compute one part only (see parts())")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.part:
        run_part(cfg, Path(args.out), args.part)
        return
    for k, v in run(cfg, Path(args.out)).items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
