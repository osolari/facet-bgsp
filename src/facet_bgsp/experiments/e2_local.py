"""E2c/E2d: finite identification, exact local rates and identify-then-solve.

``single`` (m = 1, A-SQ, A-FULL), per gamma on a grid and per replicate:
  * margin delta_star, radius r_star (Theorem thm:c-identification), the
    identification index k_id, the radius-entry index k_in >= k_id, and the
    number of iterates inside the radius with a different pattern (must be 0);
  * predicted rate rho_star = lambda_max(PQP|_T) / lambda_star (Proposition
    prop:c-local-rate) against the observed geometric rate;
  * cell branch: lambda_star >= lambda_1(Q) (global maximiser of the cell
    quadratic on the sphere) or lambda_2(Q) < lambda_star < lambda_1(Q);
  * identify-then-solve: after the pattern is stable for ``window`` iterates the
    secular equation of the cell is solved; success means the solution lies in
    the cell and reproduces the A-FULL limit.
``block`` (m = 3, A-SQ): spectral radius of D Phi(X_star)|_T from the polar
differential (Proposition prop:block-local) against the observed A-FULL rate,
and the extreme eigenvalues of the Riemannian Hessian at the limit.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import brentq

from facet_bgsp.experiments._core import (
    PAPER_ROOT,
    margin,
    objective,
    planted,
    polar,
    random_stiefel,
    run_afull,
    supports_signs,
    write_csv,
    write_numbers,
    write_provenance,
)
from facet_bgsp.experiments._style import PRINT_WIDTH, apply_style, decade_ticks, full_spines


# ------------------------------------------------------------------ cell algebra
def cell(
    a: np.ndarray, pattern: np.ndarray, gamma: float, mu: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    s_idx = np.flatnonzero(pattern)
    a_s = a[:, s_idx]
    return mu**2 * a_s @ a_s.T, mu * gamma * a_s @ pattern[s_idx]


def secular_solve(q: np.ndarray, b: np.ndarray) -> tuple[np.ndarray | None, float]:
    """Local-non-global root of the cell secular equation (Theorem thm:cell-structure).

    With ``psi(lam) = ||(Q - lam I)^{-1} b||^2``, returns ``x = (Q - lam I)^{-1} b`` for the
    unique root of ``psi = 1`` in ``(lambda_2(Q), lambda_1(Q))`` with ``psi' > 0``; ``psi`` is
    strictly convex there, so the root lies on its increasing branch.
    """
    lam, u = np.linalg.eigh(q)
    beta = u.T @ b
    l1, l2 = lam[-1], lam[-2]
    if np.linalg.norm(b) == 0 or abs(beta[-1]) < 1e-14 * np.linalg.norm(b) or l1 - l2 <= 1e-12 * l1:
        return None, float("nan")

    def psi(t: float) -> float:
        return float(np.sum(beta**2 / (lam - t) ** 2))

    def dpsi(t: float) -> float:
        return float(np.sum(2 * beta**2 / (lam - t) ** 3))

    span = l1 - l2
    lo, hi = l2 + 1e-14 * span, l1 - 1e-14 * span
    while dpsi(lo) > 0:  # dpsi -> -inf at l2+ unless beta_2 = 0
        lo = l2 + (lo - l2) * 1e-3
        if lo - l2 < 1e-300:
            break
    tmin = brentq(dpsi, lo, hi, xtol=1e-15 * l1) if dpsi(lo) < 0 else lo
    if psi(tmin) >= 1.0:
        return None, float("nan")
    root = brentq(
        lambda t: psi(t) - 1.0, tmin, hi, xtol=1e-15 * l1, rtol=4 * np.finfo(float).eps, maxiter=500
    )
    x = u @ (beta / (lam - root))
    return x / np.linalg.norm(x), root


def tangent_basis(x: np.ndarray) -> np.ndarray:
    """Orthonormal basis of T_X St(p, m), as an array of shape (d, p, m)."""
    p, m = x.shape
    full = np.linalg.qr(np.hstack([x, np.random.default_rng(0).normal(size=(p, p - m))]))[0]
    xp = full[:, m:]
    basis = []
    for i in range(m):
        for j in range(i + 1, m):
            w = np.zeros((m, m))
            w[i, j], w[j, i] = 1 / np.sqrt(2), -1 / np.sqrt(2)
            basis.append(x @ w)
    for a_ in range(p - m):
        for j in range(m):
            e = np.zeros((p, m))
            e[:, j] = xp[:, a_]
            basis.append(e)
    return np.array(basis)


def dpolar(g: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Differential of Polar at full-rank ``g`` (Sylvester form, Lemma lem:polar-differential)."""
    u, s, vt = np.linalg.svd(g, full_matrices=False)
    uq = u @ vt
    pmat = vt.T @ np.diag(s) @ vt
    rhs = uq.T @ h - h.T @ uq
    # solve P Omega + Omega P = rhs in the eigenbasis of P
    r = vt @ rhs @ vt.T
    om = vt.T @ (r / (s[:, None] + s[None, :])) @ vt
    return uq @ om + (h - uq @ (uq.T @ h)) @ np.linalg.inv(pmat)


def block_jacobian(a: np.ndarray, x: np.ndarray, pattern: np.ndarray, gamma: float) -> np.ndarray:
    qs = [cell(a, pattern[:, j], gamma)[0] for j in range(x.shape[1])]
    bs = [cell(a, pattern[:, j], gamma)[1] for j in range(x.shape[1])]
    g = np.column_stack([2 * (qs[j] @ x[:, j] - bs[j]) for j in range(x.shape[1])])
    basis = tangent_basis(x)
    imgs = []
    for e in basis:
        de = np.column_stack([2 * qs[j] @ e[:, j] for j in range(x.shape[1])])
        imgs.append(dpolar(g, de))
    return np.array([[float(np.sum(bi * im)) for im in imgs] for bi in basis])


def stiefel_hessian(a: np.ndarray, x: np.ndarray, pattern: np.ndarray, gamma: float) -> np.ndarray:
    m = x.shape[1]
    qs = [cell(a, pattern[:, j], gamma)[0] for j in range(m)]
    bs = [cell(a, pattern[:, j], gamma)[1] for j in range(m)]
    grad = np.column_stack([2 * (qs[j] @ x[:, j] - bs[j]) for j in range(m)])
    sym = 0.5 * (x.T @ grad + grad.T @ x)
    basis = tangent_basis(x)
    imgs = []
    for e in basis:
        v = np.column_stack([2 * qs[j] @ e[:, j] for j in range(m)]) - e @ sym
        imgs.append(v - x @ (0.5 * (x.T @ v + v.T @ x)))
    h = np.array([[float(np.sum(bi * im)) for im in imgs] for bi in basis])
    return 0.5 * (h + h.T)


def observed_rate(errors: np.ndarray, lo: float, hi: float) -> tuple[float, int]:
    """Geometric mean of the last three error ratios with e_k in (lo, hi)."""
    e = np.asarray(errors)
    ok = np.flatnonzero((e[:-1] < hi) & (e[:-1] > lo) & (e[1:] > 0))
    if ok.size < 3:
        return float("nan"), int(ok.size)
    last = ok[-3:]
    return float(np.exp(np.mean(np.log(e[last + 1] / e[last])))), int(ok.size)


# ------------------------------------------------------------------- experiments
trace_store: dict = {}


def single(cfg: dict, rows: list[dict], skipped: dict) -> None:
    c = cfg["single"]
    for gi, gamma in enumerate(c["gammas"]):
        for rep in range(int(c["replicates"])):
            rng = np.random.default_rng([int(cfg["seed"]), 1, gi, rep])
            a, _, _ = planted(c["p"], c["n"], 2, c["k"], c["sv"], c["noise"], rng)
            obj = objective(a, "sq", gamma)
            x0 = random_stiefel(c["p"], 1, rng)
            r = run_afull(obj, x0, int(c["iterations"]))
            xs = r.final
            pats = [supports_signs(obj, x) for x in r.iterates]
            pstar = pats[-1]
            if obj.value(xs) <= 0 or not np.any(pstar):
                skipped["all_dead"] += 1
                continue
            dstar = margin(obj, xs)
            rstar = dstar / float(np.max(np.linalg.norm(a, axis=0)))
            err = np.array([np.linalg.norm(x - xs) for x in r.iterates])
            diff = np.array([not np.array_equal(pp, pstar) for pp in pats])
            k_id = int(np.flatnonzero(diff)[-1] + 1) if diff.any() else 0
            outside = err >= rstar
            k_in = int(np.flatnonzero(outside[:-1])[-1] + 1) if outside[:-1].any() else 0
            violations = int(np.sum(diff & ~outside))
            q, b = cell(a, pstar[:, 0], gamma)
            lam_q = np.linalg.eigvalsh(q)
            lam_star = float(xs[:, 0] @ (q @ xs[:, 0] - b))
            pm = np.eye(c["p"]) - xs @ xs.T
            tq = np.linalg.eigvalsh(pm @ q @ pm)
            mu1 = float(np.sort(tq)[-1]) if lam_star > 0 else float("nan")
            rho = mu1 / lam_star
            obs, npts = observed_rate(err, c["rate_window"][0], c["rate_window"][1])
            # identify-then-solve
            w = int(c["window"])
            k_det = next(
                (
                    k
                    for k in range(w, len(pats))
                    if all(np.array_equal(pats[k], pats[k - i]) for i in range(1, w))
                ),
                None,
            )
            its = {"its_success": False, "its_error": float("nan"), "its_saved": float("nan")}
            if k_det is not None:
                qd, bd = cell(a, pats[k_det][:, 0], gamma)
                xsol, _ = secular_solve(qd, bd)
                if xsol is not None:
                    xsol = xsol[:, None]
                    if float(xsol[:, 0] @ xs[:, 0]) < 0:
                        xsol = -xsol
                    in_cell = (
                        np.array_equal(supports_signs(obj, xsol), pats[k_det])
                        and margin(obj, xsol) > 0
                    )
                    fixed = np.linalg.norm(polar(obj.gradient(xsol))[0] - xsol) < 1e-10
                    its["its_success"] = bool(in_cell and fixed)
                    its["its_error"] = float(np.linalg.norm(xsol - xs))
                    hit = np.flatnonzero(err[k_det:] < 1e-12)
                    its["its_saved"] = int(hit[0]) if hit.size else float("nan")
            if gi == int(c["illustrate"][0]) and rep == int(c["illustrate"][1]):
                trace_store["err"] = err
                trace_store["k_id"], trace_store["k_in"], trace_store["k_det"] = k_id, k_in, k_det
                trace_store["its_error"] = its["its_error"]
                trace_store["rho"] = rho
            rows.append(
                {
                    "setting": "single",
                    "gamma": gamma,
                    "rep": rep,
                    "delta_star": dstar,
                    "r_star": rstar,
                    "k_id": k_id,
                    "k_in": k_in,
                    "violations": violations,
                    "dist_at_id_over_r": float(err[k_id] / rstar)
                    if k_id < len(err)
                    else float("nan"),
                    "support": int(np.count_nonzero(pstar)),
                    "lam_star": lam_star,
                    "lam1_q": float(lam_q[-1]),
                    "lam2_q": float(lam_q[-2]),
                    "branch": "global" if lam_star >= lam_q[-1] - 1e-9 * lam_q[-1] else "local",
                    "dpsi_pos": bool(
                        gamma > 0
                        and np.sum(
                            (np.linalg.eigh(q)[1].T @ b) ** 2
                            / (np.linalg.eigvalsh(q) - lam_star) ** 3
                        )
                        > 0
                    ),
                    "rho_pred": rho,
                    "rho_obs": obs,
                    "rate_points": npts,
                    "k_det": k_det,
                    **its,
                }
            )


def block(cfg: dict, rows: list[dict], skipped: dict) -> None:
    c = cfg["block"]
    for gi, gamma in enumerate(c["gammas"]):
        for rep in range(int(c["replicates"])):
            rng = np.random.default_rng([int(cfg["seed"]), 2, gi, rep])
            a, u, _ = planted(c["p"], c["n"], c["m"], c["k"], c["sv"], c["noise"], rng)
            obj = objective(a, "sq", gamma)
            x0 = np.linalg.qr(u + 0.3 * rng.normal(size=u.shape))[0]
            r = run_afull(obj, x0, int(c["iterations"]))
            xs = r.final
            pstar = supports_signs(obj, xs)
            if min(r.sigma_min[-5:]) < 1e-8 or margin(obj, xs) <= 0:
                skipped["block_degenerate"] += 1
                continue
            jac = block_jacobian(a, xs, pstar, gamma)
            # finite-difference check of the polar differential along one tangent direction
            e = tangent_basis(xs)[0]
            eps = 1e-6
            fd = (polar(obj.gradient(xs + eps * e))[0] - polar(obj.gradient(xs - eps * e))[0]) / (
                2 * eps
            )
            qs = [cell(a, pstar[:, j], gamma) for j in range(c["m"])]
            g = np.column_stack([2 * (qs[j][0] @ xs[:, j] - qs[j][1]) for j in range(c["m"])])
            an = dpolar(g, np.column_stack([2 * qs[j][0] @ e[:, j] for j in range(c["m"])]))
            fd_err = float(np.linalg.norm(fd - an) / max(1e-300, np.linalg.norm(an)))
            rho_full = float(np.max(np.abs(np.linalg.eigvals(jac))))
            err = np.array([np.linalg.norm(x - xs) for x in r.iterates])
            obs_full, n_full = observed_rate(err, c["rate_window"][0], c["rate_window"][1])
            hess = stiefel_hessian(a, xs, pstar, gamma)
            hv = np.linalg.eigvalsh(hess)
            rows.append(
                {
                    "setting": "block",
                    "gamma": gamma,
                    "rep": rep,
                    "delta_star": margin(obj, xs),
                    "rho_pred": rho_full,
                    "rho_obs": obs_full,
                    "rate_points": n_full,
                    "fd_rel_err": fd_err,
                    "hess_max": float(hv[-1]),
                    "hess_min": float(hv[0]),
                }
            )


def run(cfg: dict, out: Path) -> dict:
    rows: list[dict] = []
    skipped = {"all_dead": 0, "block_degenerate": 0}
    single(cfg, rows, skipped)
    block(cfg, rows, skipped)
    write_csv(out / "e2_local.csv", rows)
    s = [r for r in rows if r["setting"] == "single"]
    bl = [r for r in rows if r["setting"] == "block"]
    write_provenance(out, cfg, single=len(s), block=len(bl), skipped=skipped)
    rel = [
        abs(r["rho_obs"] - r["rho_pred"]) / r["rho_pred"]
        for r in s
        if np.isfinite(r["rho_obs"]) and r["rho_pred"] > 1e-6
    ]
    pos = [r for r in s if r["gamma"] > 0]
    relb = [
        abs(r["rho_obs"] - r["rho_pred"]) / r["rho_pred"] for r in bl if np.isfinite(r["rho_obs"])
    ]
    its = [r for r in s if r["k_det"] is not None]

    def fmt(vals, fn, spec):
        vals = [v for v in vals if v is not None and np.isfinite(v)]
        return format(fn(vals), spec) if vals else "n/a"

    macros = {
        "LocRuns": str(len(s)),
        "LocViolations": str(sum(r["violations"] for r in s)),
        "LocKinOverKid": f"{np.median([r['k_in'] / max(1, r['k_id']) for r in s]):.1f}",
        "LocIdDistRatio": f"{np.nanmedian([r['dist_at_id_over_r'] for r in s]):.0f}",
        "LocAttempted": str(len(cfg["single"]["gammas"]) * int(cfg["single"]["replicates"])),
        "LocKidMax": str(max(r["k_id"] for r in s)),
        "LocRateMedErr": fmt([100 * v for v in rel], np.median, ".2f"),
        "LocRateMaxErr": fmt([100 * v for v in rel], np.max, ".1f"),
        "LocRateCount": str(len(rel)),
        "LocPositiveRuns": str(len(pos)),
        "LocLocalBranch": str(sum(r["lam2_q"] < r["lam_star"] < r["lam1_q"] for r in pos)),
        "LocItsCount": str(sum(r["gamma"] > 0 for r in its)),
        "LocItsSuccess": fmt(
            [100 * np.mean([r["its_success"] for r in its if r["gamma"] > 0])], np.mean, ".0f"
        ),
        "LocItsErr": fmt([r["its_error"] for r in its if r["its_success"]], np.max, ".0e"),
        "LocItsSaved": fmt([r["its_saved"] for r in its if r["its_success"]], np.median, ".0f"),
        "BlockRuns": str(len(bl)),
        "BlockRateMedErr": fmt([100 * v for v in relb], np.median, ".2f"),
        "BlockRateMaxErr": fmt([100 * v for v in relb], np.max, ".1f"),
        "BlockFdErr": fmt([r["fd_rel_err"] for r in bl], np.max, ".0e"),
        "BlockRhoMax": fmt([r["rho_pred"] for r in bl], np.max, ".3f"),
    }
    write_numbers(out / "numbers.tex", macros)
    if cfg.get("figure", True):
        apply_style("print")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(PRINT_WIDTH, 2.3))
        ax = axes[0]
        kid = np.array([r["k_id"] for r in s])
        kin = np.array([r["k_in"] for r in s])
        ld = np.array([np.log10(1 / r["delta_star"]) for r in s])
        ax.scatter(ld, kin, s=7, color="goldenrod", label=r"$k_{\mathrm{in}}$ (radius entry)")
        ax.scatter(ld, kid, s=7, color="steelblue", label=r"$k_{\mathrm{id}}$ (identification)")
        ax.set_xlabel(r"$\log_{10}(1/\delta_\star)$")
        ax.set_ylabel("iteration")
        ax.legend(loc="upper left", handletextpad=0.1, borderaxespad=0.3)
        ax.set_title("identification")
        ax = axes[1]
        pr = np.array([r["rho_pred"] for r in s])
        ob = np.array([r["rho_obs"] for r in s])
        glob = np.array([r["branch"] == "global" for r in s])
        ax.scatter(pr[glob], ob[glob], s=7, color="steelblue", label=r"$\gamma=0$")
        ax.scatter(
            pr[~glob], ob[~glob], s=9, marker="^", color="crimson", label=r"$\gamma>0$, $m=1$"
        )
        pb = np.array([r["rho_pred"] for r in bl])
        obb = np.array([r["rho_obs"] for r in bl])
        ax.scatter(pb, obb, s=8, marker="s", color="forestgreen", label=r"$m=3$")
        lim = [0, 1]
        ax.plot(lim, lim, color="black", lw=1.0)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel(r"predicted $\rho_\star$")
        ax.set_ylabel("observed rate")
        ax.legend(loc="upper left", handletextpad=0.1, borderaxespad=0.3)
        ax.set_title("local rate of polar ascent")
        ax = axes[2]
        e = trace_store["err"]
        ks = np.arange(e.size)
        ax.semilogy(ks, np.maximum(e, 1e-17), color="steelblue", label=r"$\|x_k-x_\star\|$")
        k0 = trace_store["k_in"]
        ax.semilogy(
            ks[k0:],
            e[k0] * trace_store["rho"] ** (ks[k0:] - k0),
            color="black",
            ls="--",
            lw=1.0,
            label=r"slope $\rho_\star$",
        )
        for key, col, lab in (
            ("k_id", "forestgreen", r"$k_{\mathrm{id}}$"),
            ("k_in", "goldenrod", r"$k_{\mathrm{in}}$"),
        ):
            ax.axvline(trace_store[key], color=col, ls=":", lw=1.2, label=lab)
        ax.scatter(
            [trace_store["k_det"]],
            [max(trace_store["its_error"], 1e-16)],
            color="crimson",
            zorder=5,
            label="identify-then-solve",
        )
        ax.set_xlim(0, min(e.size, 6 * max(10, trace_store["k_in"])))
        ax.set_ylim(1e-17, 10)
        ax.set_xlabel("iteration $k$")
        ax.set_title("one run, $m=1$")
        ax.legend(loc="upper right", handlelength=1.4, handletextpad=0.3, borderaxespad=0.3)
        decade_ticks(ax)
        for ax in axes:
            full_spines(ax)
        fig.tight_layout(w_pad=0.6)
        fig.savefig(out / "e2_local.png")
        plt.close(fig)
    return macros


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=str(PAPER_ROOT / "configs/e2_local.yaml"))
    ap.add_argument("--out", default=str(PAPER_ROOT / "runs/e2_local"))
    args = ap.parse_args()
    for k, v in run(yaml.safe_load(Path(args.config).read_text()), Path(args.out)).items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
