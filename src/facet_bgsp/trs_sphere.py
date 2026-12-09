"""Exact three-dimensional picture of the identified cell (manuscript Figure ``fig:trs-cell-3d``).

Usage (from ``papers/p1-bgsp``): ``python -m facet_bgsp.trs_sphere``. Writes
``<manuscript>/shared/figures/generated/trs-sphere.tex``: TikZ coordinates of the
level sets of ``q(x) = x^T Q x - 2 b^T x`` on the visible hemisphere of the unit
sphere, the stationary points of ``q`` on the sphere, and two polar-ascent orbits
``x <- (Qx - b)/||Qx - b||``, all in orthographic projection. The figure file
``shared/figures/fig-trs-cell-3d.tex`` draws them.

The instance is ``Q = diag(4, 1, 0.4)`` and ``b = (0.15, 1.25, 1.3)``. Its
stationary points on the sphere are the roots of the secular equation
``||(Q - lambda I)^{-1} b|| = 1``: a global maximiser, the local-non-global
maximiser ``x_star`` (``lambda_2 < lambda_star < lambda_1``), a saddle and a
global minimiser. The two-dimensional instance of ``fig-trs-circle.tex``
(``Q = diag(3, 1)``, ``b = (0.45, 0.45)``) is checked by ``circle_instance``.
"""

from __future__ import annotations

import itertools

import numpy as np
from numpy.polynomial import polynomial as npoly

Q_DIAG = np.array([4.0, 1.0, 0.4])
B = np.array([0.15, 1.25, 1.3])
RADIUS_CM = 2.35
LEVELS = (-2.0, -0.5, 1.0, 2.5, 3.6, 4.15, 4.6, 4.95, 5.15)
STEP_CM = 0.04  # thinning of the level-set polylines


def stationary_points(lam: np.ndarray, b: np.ndarray) -> list[dict]:
    """Roots of the secular equation, with the type of each stationary point."""
    sq = [npoly.polymul([l_, -1.0], [l_, -1.0]) for l_ in lam]
    lhs = np.array([1.0])
    for s in sq:
        lhs = npoly.polymul(lhs, s)
    rhs = np.array([0.0])
    for i in range(lam.size):
        t = np.array([b[i] ** 2])
        for j in range(lam.size):
            if j != i:
                t = npoly.polymul(t, sq[j])
        rhs = npoly.polyadd(rhs, t)
    roots = npoly.polyroots(npoly.polysub(lhs, rhs))
    roots = np.sort(np.real(roots[np.abs(np.imag(roots)) < 1e-9]))
    q_mat = np.diag(lam)
    out = []
    for r in roots:
        x = b / (lam - r)
        if abs(np.linalg.norm(x) - 1.0) > 1e-8:
            continue
        p = np.eye(lam.size) - np.outer(x, x)
        w = np.linalg.eigvalsh(p @ (q_mat - r * np.eye(lam.size)) @ p)
        w = w[np.argsort(np.abs(w))][1:]  # drop the normal direction
        kind = "max" if np.all(w < 0) else "min" if np.all(w > 0) else "saddle"
        out.append({"lam": float(r), "x": x, "kind": kind, "q": float(x @ q_mat @ x - 2 * b @ x)})
    return out


def polar_orbit(x0: np.ndarray, iterations: int = 60) -> np.ndarray:
    q_mat = np.diag(Q_DIAG)
    xs = [x0 / np.linalg.norm(x0)]
    for _ in range(iterations):
        v = q_mat @ xs[-1] - B
        xs.append(v / np.linalg.norm(v))
    return np.array(xs)


def view_basis(
    x_local: np.ndarray, x_global: np.ndarray, x_saddle: np.ndarray, tilt_deg: float = 20.0
) -> np.ndarray:
    """Rows: screen x, screen y, viewing direction (towards the viewer).

    The view looks along the sum of the two maximisers and the saddle, with
    ``x_star`` to the right, tilted by ``tilt_deg`` so the sphere is seen from above.
    """
    v = x_local + x_global + 0.6 * x_saddle
    v /= np.linalg.norm(v)
    ex = x_local - x_global
    ex -= (ex @ v) * v
    ex /= np.linalg.norm(ex)
    ey = np.cross(v, ex)
    t = np.radians(tilt_deg)
    v = np.cos(t) * v + np.sin(t) * ey
    ey = np.cross(v, ex)
    return np.vstack([ex, ey, v])


def level_sets(basis: np.ndarray) -> dict[float, list[np.ndarray]]:
    import contourpy

    theta = np.linspace(0.0, np.pi, 721)
    phi = np.linspace(-np.pi, np.pi, 1441)
    th, ph = np.meshgrid(theta, phi, indexing="ij")
    pts = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], axis=-1)
    q = np.einsum("...i,i,...i->...", pts, Q_DIAG, pts) - 2 * pts @ B
    gen = contourpy.contour_generator(x=phi, y=theta, z=q)
    out: dict[float, list[np.ndarray]] = {}
    for level in LEVELS:
        segs = []
        for line in gen.lines(level):
            p, t = line[:, 0], line[:, 1]
            xyz = np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], axis=-1)
            scr = xyz @ basis.T
            visible = scr[:, 2] > 0.0
            # split into visible runs
            start = None
            for i, vis in enumerate([*visible, False]):
                if vis and start is None:
                    start = i
                elif not vis and start is not None:
                    if i - start >= 2:
                        segs.append(scr[start:i, :2] * RADIUS_CM)
                    start = None
        out[level] = [_thin(s) for s in segs]
    return out


def _thin(seg: np.ndarray) -> np.ndarray:
    keep = [0]
    for i in range(1, len(seg)):
        if np.linalg.norm(seg[i] - seg[keep[-1]]) >= STEP_CM:
            keep.append(i)
    if keep[-1] != len(seg) - 1:
        keep.append(len(seg) - 1)
    return seg[keep]


def circle_instance() -> dict:
    """Check the numbers quoted in ``fig-trs-circle.tex`` and ``fig-trs-secular.tex``."""
    lam, b = np.array([3.0, 1.0]), np.array([0.45, 0.45])
    pts = stationary_points(lam, b)
    x_star = next(p for p in pts if p["kind"] == "max" and lam[1] < p["lam"] < lam[0])
    t = np.array([-x_star["x"][1], x_star["x"][0]])
    rho = float(t @ np.diag(lam) @ t) / x_star["lam"]
    return {"multipliers": [round(p["lam"], 4) for p in pts], "rho_star": round(rho, 3)}


def _fmt(p: np.ndarray) -> str:
    return f"({p[0]:.3f},{p[1]:.3f})"


def main() -> None:
    from facet_bgsp.export import DEST

    pts = stationary_points(Q_DIAG, B)
    maxima = sorted((p for p in pts if p["kind"] == "max"), key=lambda p: p["q"])
    x_local, x_global = maxima[0]["x"], maxima[1]["x"]
    x_saddle = next(p["x"] for p in pts if p["kind"] == "saddle")
    basis = view_basis(x_local, x_global, x_saddle)
    lam_star = maxima[0]["lam"]
    p_mat = np.linalg.svd(np.eye(3) - np.outer(x_local, x_local))[0][:, :2]
    rho = float(np.linalg.eigvalsh(p_mat.T @ np.diag(Q_DIAG) @ p_mat).max()) / lam_star
    # two starts on either side of the saddle: one orbit converges to x_star,
    # the other to the global maximiser
    _, ey, ev = basis
    starts = {
        "TrsOrbit": (0.3 * x_local + 0.6 * x_saddle + 0.3 * ev - 0.8 * ey, x_local),
        "TrsOrbitG": (0.7 * x_saddle + 0.5 * ev - 0.5 * ey, x_global),
    }
    orbits = {}
    for name, (x0, target) in starts.items():
        orbit = polar_orbit(x0, iterations=200)
        assert np.linalg.norm(orbit[-1] - target) < 1e-8, f"{name} must converge to its maximiser"
        q_orbit = [float(x @ np.diag(Q_DIAG) @ x - 2 * B @ x) for x in orbit]
        assert all(b_ >= a_ - 1e-12 for a_, b_ in itertools.pairwise(q_orbit)), "q must increase"
        assert (orbit[0] @ ev) > 0, "the start must be on the visible hemisphere"
        orbits[name] = (orbit @ basis.T)[:, :2] * RADIUS_CM

    lines = [
        "% Generated by facet_bgsp.trs_sphere. Do not edit by hand.",
        f"% Q = diag{tuple(Q_DIAG.tolist())}, b = {tuple(B.tolist())}; "
        f"lambda_star = {lam_star:.4f}, rho_star = {rho:.3f}, lambda_2/lambda_1 = "
        f"{Q_DIAG[1] / Q_DIAG[0]:.3f}.",
        f"\\gdef\\TrsSphereRadius{{{RADIUS_CM}}}",
        f"\\gdef\\TrsSphereRho{{{rho:.2f}}}",
    ]
    for p in pts:
        scr = basis @ p["x"]
        name = {"max": "TrsMax", "min": "TrsMin", "saddle": "TrsSaddle"}[p["kind"]]
        if p["kind"] == "max":
            name = "TrsStar" if p is maxima[0] else "TrsGlobalMax"
        lines.append(
            f"\\coordinate ({name}) at {_fmt(scr[:2] * RADIUS_CM)}; "
            f"% q = {p['q']:.3f}, lambda = {p['lam']:.4f}, "
            f"{'front' if scr[2] > 0 else 'back'}"
        )
    for name, scr_orbit in orbits.items():
        path = scr_orbit[:14]
        lines.append(f"\\coordinate ({name}Start) at {_fmt(path[0])};")
        lines.append(f"\\def\\{name}Path{{" + " ".join(_fmt(p) for p in path) + "}")
    for level, segs in level_sets(basis).items():
        for seg in segs:
            lines.append(
                f"\\draw[trslevel] plot coordinates {{{' '.join(_fmt(p) for p in seg)}}}; "
                f"% q = {level}"
            )
    out = DEST / "figures/generated/trs-sphere.tex"
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}; lambda_star={lam_star:.4f} rho_star={rho:.3f}; {circle_instance()}")


if __name__ == "__main__":
    main()
