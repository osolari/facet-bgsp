"""Neuron-ensemble selection for E3 at matched cardinality (P1 Section sec:e3).

Every method returns, for one layer, an ``(L, k)`` integer array: row ``l`` is
the ensemble of ``k`` neurons for language ``l``. ``A`` is the selection-set
matrix (sentences x neurons, mean-pooled activations) after centring and
scaling every neuron to unit variance; constant neurons are excluded.

Loading-based methods (A-SUM, A-SQ, PCA, varimax, SparsePCA) first select a
joint support of ``K = L k`` neurons with loadings ``V`` (rows outside the
support are zero) and then assign neurons to languages by the projected
language contrast ``F = D V (V^T V)^+ V^T``, where row ``l`` of ``D`` is the
mean of language ``l`` minus the average of the language means. So these
methods differ only in their support and loading span. The contrast baseline
ranks ``D`` itself over all neurons.

A-SUM and A-SQ use a torch transcription of the library's A-FULL iteration
(:class:`facet.solvers.FullPolarSolver` on
:class:`facet.objectives.SumNormThresholdObjective` /
:class:`facet.objectives.SquaredThresholdObjective`, unit weights), so the
threshold search runs on a GPU; ``tests/test_e3_smoke.py`` checks that it
reproduces the library iterates. The support-conditioned refit is the
library's :func:`facet.refit.refit_block` (mask first, then normalise).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from facet.refit import refit_block

_TINY = 1e-12


# ---------------------------------------------------------------------- data prep
@dataclass
class Layer:
    """Standardised selection data of one layer."""

    A: np.ndarray  # (p, n) float64, centred, unit-variance columns (zero for constant ones)
    keep: np.ndarray  # (n,) bool, non-constant neurons
    labels: np.ndarray  # (p,) int in [0, L)
    L: int

    @property
    def n(self) -> int:
        return int(self.A.shape[1])

    def contrasts(self) -> np.ndarray:
        """``D``: language means minus their average, shape (L, n)."""
        means = np.stack([self.A[self.labels == j].mean(0) for j in range(self.L)])
        return means - means.mean(0, keepdims=True)


def standardise(act: np.ndarray, labels: np.ndarray, L: int) -> Layer:
    a = np.asarray(act, dtype=np.float64)
    a = a - a.mean(0, keepdims=True)
    sd = a.std(0)
    keep = sd > 1e-8 * max(1.0, float(sd.max(initial=0.0)))
    a[:, keep] /= sd[keep]
    a[:, ~keep] = 0.0
    return Layer(a, keep, np.asarray(labels, dtype=int), L)


def between_layer(act: np.ndarray, labels: np.ndarray, L: int) -> Layer:
    """Language-mean design: row ``l`` is the mean of language ``l`` minus the average of
    the language means, each neuron scaled by its pooled within-language standard
    deviation. The matrix has rank at most ``L - 1``."""
    a = np.asarray(act, dtype=np.float64)
    labels = np.asarray(labels, dtype=int)
    means = np.stack([a[labels == j].mean(0) for j in range(L)])
    sw = np.sqrt(((a - means[labels]) ** 2).mean(0))
    keep = sw > 1e-8 * max(1.0, float(sw.max(initial=0.0)))
    Ab = means - means.mean(0, keepdims=True)
    Ab[:, keep] /= sw[keep]
    Ab[:, ~keep] = 0.0
    return Layer(Ab, keep, np.arange(L), L)


def _top(scores: np.ndarray, k: int, allowed: np.ndarray | None = None) -> np.ndarray:
    s = np.asarray(scores, dtype=float).copy()
    if allowed is not None:
        s[~allowed] = -np.inf
    if int(np.sum(np.isfinite(s))) < k:
        raise ValueError(f"fewer than k={k} eligible units")
    idx = np.argpartition(-s, k - 1)[:k]
    return idx[np.argsort(-s[idx], kind="stable")].astype(np.int64)


def ensembles_from_scores(S: np.ndarray, k: int, allowed: np.ndarray | None = None) -> np.ndarray:
    """Top-``k`` units per language from a score matrix ``S`` of shape (L, n)."""
    return np.stack([_top(S[j], k, allowed) for j in range(S.shape[0])])


# ------------------------------------------------------------------ simple rules
def contrast(layer: Layer, k: int) -> np.ndarray:
    return ensembles_from_scores(layer.contrasts(), k, layer.keep)


def random_ensembles(layer: Layer, k: int, rng: np.random.Generator) -> np.ndarray:
    pool = np.flatnonzero(layer.keep)
    return np.stack([rng.choice(pool, size=k, replace=False) for _ in range(layer.L)])


def lape(
    pos: np.ndarray, ntok: np.ndarray, labels: np.ndarray, L: int, k: int, quantile: float = 0.95
) -> np.ndarray:
    """LAPE (Tang et al. 2024) restricted to one layer at budget ``k`` per language.

    Activation probability ``P[l, i]`` = share of language-``l`` tokens on which
    neuron ``i`` is active; entropy of the normalised profile ``P[:, i]``.
    Neuron ``i`` is eligible for ``l`` when ``P[l, i]`` reaches the
    ``quantile`` of all probabilities in the layer; eligible neurons are ranked
    by increasing entropy, and a shortfall is filled by the normalised
    probability.
    """
    counts = np.stack([pos[labels == j].sum(0, dtype=np.float64) for j in range(L)])
    tokens = np.array([ntok[labels == j].sum(dtype=np.float64) for j in range(L)])
    P = counts / np.maximum(tokens[:, None], 1.0)
    Pn = P / np.maximum(P.sum(0, keepdims=True), _TINY)
    H = -(Pn * np.log(np.where(Pn > 0, Pn, 1.0))).sum(0)
    tau = np.quantile(P, quantile)
    S = np.where(tau <= P, 1e6 - H[None, :], Pn)
    return ensembles_from_scores(S, k, P.max(0) > 0)


def _kurtosis(x: np.ndarray) -> np.ndarray:
    c = x - x.mean(0, keepdims=True)
    m2 = (c * c).mean(0)
    m4 = (c**4).mean(0)
    return np.where(m2 > _TINY, m4 / np.maximum(m2 * m2, _TINY), 0.0)


def crane(rel: np.ndarray, labels: np.ndarray, L: int, k: int) -> np.ndarray:
    """Relevance-kurtosis specificity (CRANE-style, Le and Li 2026), one layer.

    ``rel`` holds per-sentence gradient-times-activation relevance of the
    sentence log-likelihood (a first-order stand-in for the AttnLRP relevance of
    the original). Kurtosis over the sentences of each language is z-scored
    across the layer's neurons; the score for ``l`` is its normalised kurtosis
    minus the largest normalised kurtosis among the other languages.
    """
    r = np.asarray(rel, dtype=np.float64)
    K = np.stack([_kurtosis(r[labels == j]) for j in range(L)])
    Kz = (K - K.mean(1, keepdims=True)) / np.maximum(K.std(1, keepdims=True), _TINY)
    S = np.empty_like(Kz)
    for j in range(L):
        others = np.delete(Kz, j, axis=0)
        S[j] = Kz[j] - others.max(0)
    return ensembles_from_scores(S, k, np.isfinite(S).all(0))


# -------------------------------------------------------- loading-based supports
def projected_ensembles(layer: Layer, V: np.ndarray, k: int) -> np.ndarray:
    """Assign support neurons to languages by ``F = D P_V`` (see module docstring)."""
    rows = np.flatnonzero(np.linalg.norm(V, axis=1) > 0)
    if rows.size < k:
        raise ValueError(f"support of size {rows.size} is smaller than k={k}")
    Vs = V[rows]
    P = Vs @ np.linalg.pinv(Vs.T @ Vs) @ Vs.T
    D = layer.contrasts()
    F = np.full((layer.L, layer.n), -np.inf)
    F[:, rows] = D[:, rows] @ P
    return ensembles_from_scores(F, k)


def pca_loadings(layer: Layer, m: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Top-``m`` right (n x m) and left (p x m) singular frames of ``A`` (ARPACK)."""
    from scipy.sparse.linalg import svds

    A = layer.A
    v0 = np.random.default_rng(seed).normal(size=min(A.shape))
    U, s, Vt = svds(A, k=m, v0=v0)
    order = np.argsort(s)[::-1]
    U, V = U[:, order], Vt[order].T
    signs = np.sign(V[np.argmax(np.abs(V), axis=0), np.arange(m)])
    return V * signs, np.linalg.qr(U * signs)[0]


def varimax(V: np.ndarray, iterations: int = 500, tol: float = 1e-8) -> np.ndarray:
    """Kaiser varimax rotation of an (n x m) loading matrix."""
    n, m = V.shape
    R = np.eye(m)
    d = 0.0
    for _ in range(iterations):
        Lm = V @ R
        u, s, vt = np.linalg.svd(V.T @ (Lm**3 - Lm @ np.diag((Lm * Lm).sum(0)) / n))
        R = u @ vt
        d_old, d = d, float(s.sum())
        if d_old > 0 and d < d_old * (1 + tol):
            break
    return V @ R


def largest_loadings(V: np.ndarray, K: int) -> np.ndarray:
    """Keep ``K`` rows: the top ``ceil(K/m)`` |loadings| of each column, trimmed or
    filled by the largest absolute loading of the row; other rows set to zero."""
    n, m = V.shape
    a = np.abs(V)
    per = math.ceil(K / m)
    chosen = set(np.argsort(-a, axis=0)[:per].ravel().tolist())
    order = np.argsort(-a.max(1), kind="stable")
    ranked = [i for i in order if i in chosen]
    if len(ranked) < K:
        ranked += [i for i in order if i not in chosen][: K - len(ranked)]
    keep = np.zeros(n, dtype=bool)
    keep[ranked[:K]] = True
    out = V.copy()
    out[~keep] = 0.0
    return out


@dataclass
class DLSparsePCA:
    """Solution of the scikit-learn SparsePCA objective (see :func:`dl_sparse_pca`)."""

    code: np.ndarray  # (n, m), sparse in the n variables
    dictionary: np.ndarray  # (m, p), rows of norm at most one
    cost: float
    iterations: int

    @property
    def components(self) -> np.ndarray:
        """Unit-norm sparse loadings, shape (n, m) (scikit-learn ``components_.T``)."""
        nrm = np.linalg.norm(self.code, axis=0)
        return self.code / np.where(nrm > 0, nrm, 1.0)


def _lasso_cd(
    B: np.ndarray, G: np.ndarray, alpha: float, C: np.ndarray, tol: float, sweeps: int
) -> np.ndarray:
    """Cyclic coordinate descent for ``min_c 1/2 c^T G c - b^T c + alpha |c|_1``, row-wise."""
    C = C.copy()
    for _ in range(sweeps):
        change = 0.0
        for j in range(G.shape[0]):
            if G[j, j] <= 0:
                C[:, j] = 0.0
                continue
            r = B[:, j] - C @ G[:, j] + C[:, j] * G[j, j]
            new = np.sign(r) * np.maximum(np.abs(r) - alpha, 0.0) / G[j, j]
            change = max(change, float(np.max(np.abs(new - C[:, j]), initial=0.0)))
            C[:, j] = new
        if change <= tol * max(float(np.max(np.abs(C), initial=0.0)), _TINY):
            break
    return C


def dl_sparse_pca(
    A: np.ndarray,
    m: int,
    alpha: float,
    *,
    code: np.ndarray | None = None,
    dictionary: np.ndarray | None = None,
    max_iter: int = 200,
    tol: float = 1e-6,
    cd_tol: float = 1e-10,
    cd_sweeps: int = 1000,
    seed: int = 0,
) -> DLSparsePCA:
    """scikit-learn's SparsePCA (Mairal et al. 2009) on centred ``A`` (p x n), vectorised.

    Minimises ``1/2 ||A^T - C D||_F^2 + alpha ||C||_1`` over the code ``C``
    (n x m) and the dictionary ``D`` (m x p) with rows of norm at most one, by
    the same alternation as ``sklearn.decomposition.dict_learning``: an exact
    lasso step for ``C`` (here coordinate descent over all n rows at once),
    one block-coordinate pass over the atoms of ``D`` with projection onto the
    unit ball (unused atoms are resampled from the data), and the relative
    cost-decrease stopping rule. Default start: the SVD start of scikit-learn.
    """
    rs = np.random.RandomState(seed)
    if code is None or dictionary is None:
        from scipy.sparse.linalg import svds

        u, s_, vt = svds(A, k=m, v0=np.random.default_rng(seed).normal(size=min(A.shape)))
        order = np.argsort(s_)[::-1]
        code = vt[order].T.copy()  # (n, m): left singular vectors of A^T
        dictionary = (s_[order, None] * u[:, order].T).copy()  # (m, p)
        big = np.argmax(np.abs(code), axis=0)
        signs = np.sign(code[big, np.arange(m)])
        code *= signs
        dictionary *= signs[:, None]
    C, D = np.array(code, dtype=float), np.array(dictionary, dtype=float)
    half_sq = 0.5 * float(np.sum(A * A))
    cost_prev = np.inf
    it = 0
    for it in range(1, max_iter + 1):
        DA = D @ A  # (m, n) = (A^T D^T)^T
        C = _lasso_cd(DA.T, D @ D.T, alpha, C, cd_tol, cd_sweeps)
        Am, B = C.T @ C, A @ C  # (m, m), (p, m)
        for k in range(m):
            if Am[k, k] > 1e-6:
                D[k] += (B[:, k] - Am[k] @ D) / Am[k, k]
            else:
                newd = A[:, rs.choice(A.shape[1])]
                D[k] = newd + rs.normal(0, 0.01 * (newd.std() or 1), size=newd.size)
                C[:, k] = 0.0
            D[k] /= max(float(np.linalg.norm(D[k])), 1.0)
        DA = D @ A
        cost = (
            half_sq
            - float(np.sum(C * DA.T))
            + 0.5 * float(np.sum((C.T @ C) * (D @ D.T)))
            + alpha * float(np.abs(C).sum())
        )
        if it > 1 and cost_prev - cost < tol * cost:
            break
        cost_prev = cost
    return DLSparsePCA(C, D, cost, it)


def sparse_pca_path(
    layer: Layer,
    m: int,
    Ks: Sequence[int],
    *,
    ratio: float = 0.85,
    refine: int = 8,
    max_iter: int = 200,
    seed: int = 0,
) -> dict[int, tuple[np.ndarray, dict[str, Any]]]:
    """SparsePCA (:func:`dl_sparse_pca`) tuned to each joint-support target ``K``.

    A warm-started path of decreasing ``alpha`` (geometric, factor ``ratio``)
    brackets every target; up to ``refine`` geometric bisection steps then find
    the smallest support ``>= K`` (stopping within 5% of ``K``). The support is
    trimmed to ``K`` rows by loading row norm.
    """
    A = layer.A

    def fit(alpha: float, warm: DLSparsePCA | None) -> tuple[int, DLSparsePCA]:
        sol = dl_sparse_pca(
            A,
            m,
            alpha,
            code=None if warm is None else warm.code,
            dictionary=None if warm is None else warm.dictionary,
            max_iter=max_iter,
            seed=seed,
        )
        return int(np.sum(np.linalg.norm(sol.code, axis=1) > 0)), sol

    path: list[tuple[float, int, DLSparsePCA]] = []
    alpha = float(np.linalg.norm(A, axis=0).max())
    warm: DLSparsePCA | None = None
    while True:
        size, sol = fit(alpha, warm)
        path.append((alpha, size, sol))
        warm = sol
        if size >= max(Ks) or alpha < 1e-8:
            break
        alpha *= ratio
    out: dict[int, tuple[np.ndarray, dict[str, Any]]] = {}
    for K in Ks:
        above = [t for t in path if t[1] >= K]
        if not above:
            raise RuntimeError(f"SparsePCA path found no support of size >= {K}")
        lo_alpha, size, sol = max(above, key=lambda t: t[0])  # largest alpha with size >= K
        higher = [t[0] for t in path if t[0] > lo_alpha]
        hi_alpha = min(higher) if higher else lo_alpha
        steps = 0
        while size > 1.05 * K and steps < refine and hi_alpha > lo_alpha:
            mid = float(np.sqrt(lo_alpha * hi_alpha))
            s_mid, sol_mid = fit(mid, sol)
            steps += 1
            if s_mid >= K:
                lo_alpha, size, sol = mid, s_mid, sol_mid
            else:
                hi_alpha = mid
        out[K] = (
            _trim_rows(sol.components, K),
            {"alpha": lo_alpha, "raw_support": size, "path_fits": len(path), "refine_fits": steps},
        )
    return out


def _trim_rows(V: np.ndarray, K: int) -> np.ndarray:
    norms = np.linalg.norm(V, axis=1)
    out = V.copy()
    if int(np.sum(norms > 0)) > K:
        out[np.argsort(-norms, kind="stable")[K:]] = 0.0
    return out


# ------------------------------------------------------------- A-SUM and A-SQ
def gpower_full(
    A: Any, x0: Any, gamma: float, kind: str, *, max_iterations: int = 500, tolerance: float = 1e-8
) -> tuple[Any, int]:
    """A-FULL ``X+ = Polar(grad F(X))`` in torch, mirroring ``FullPolarSolver``.

    ``kind="sum"``: ``F = sum_j ||Soft_gamma(A^T x_j)||``, gradient ``A Z`` with
    ``z_j = Soft / ||Soft||`` (zero for an empty column); ``kind="sq"``:
    ``F = ||Soft_gamma(A^T X)||_F^2``, gradient ``2 A Soft``. Stops when the
    step or the change in value falls to ``tolerance``.
    """
    import torch

    def soft(x: torch.Tensor) -> torch.Tensor:
        c = A.T @ x
        return torch.sign(c) * torch.clamp(c.abs() - gamma, min=0.0)

    def value(s: torch.Tensor) -> float:
        return float(s.norm(dim=0).sum()) if kind == "sum" else float((s * s).sum())

    def grad(s: torch.Tensor) -> torch.Tensor:
        if kind == "sum":
            nrm = s.norm(dim=0, keepdim=True)
            z = torch.where(nrm > 0, s / torch.clamp(nrm, min=1e-300), torch.zeros_like(s))
            return A @ z
        return 2.0 * (A @ s)

    x = x0
    s = soft(x)
    prev = value(s)
    for it in range(max_iterations):
        g = grad(s)
        if float(g.norm()) == 0.0:
            return x, it
        u, _, vh = torch.linalg.svd(g, full_matrices=False)
        cand = u @ vh
        s_c = soft(cand)
        val = value(s_c)
        step = float((cand - x).norm())
        if step <= tolerance or abs(val - prev) <= tolerance:
            return cand, it + 1
        x, s, prev = cand, s_c, val
    return x, max_iterations


@dataclass
class GPowerFit:
    V: np.ndarray  # (n, m) refit loadings, K nonzero rows
    gamma: float
    raw_support: int
    dead_components: int
    iterations: list[int] = field(default_factory=list)


def gpower_loadings(
    layer: Layer,
    m: int,
    K: int,
    kind: str,
    x0: np.ndarray,
    *,
    device: str = "cpu",
    dtype: str = "float64",
    max_iterations: int = 500,
    tolerance: float = 1e-8,
    max_steps: int = 60,
    slack: float = 0.05,
) -> GPowerFit:
    """A-SUM/A-SQ at a common threshold bisected to the smallest joint support >= K.

    Each trial threshold is warm-started from the last accepted solution. The
    final support is trimmed to ``K`` rows by raw thresholded loading norm and
    refit with :func:`facet.refit.refit_block`.
    """
    import torch

    tdt = getattr(torch, dtype)
    A = torch.as_tensor(layer.A, dtype=tdt, device=device)
    x_warm = torch.as_tensor(x0, dtype=tdt, device=device)
    lo, hi = 0.0, float(A.norm(dim=0).max())
    best: tuple[int, float, torch.Tensor] | None = None
    iters: list[int] = []
    for _ in range(max_steps):
        g = 0.5 * (lo + hi)
        x, it = gpower_full(A, x_warm, g, kind, max_iterations=max_iterations, tolerance=tolerance)
        iters.append(it)
        c = A.T @ x
        size = int(((c.abs() > g).any(1)).sum())
        if size >= K:
            lo = g
            if best is None or size < best[0]:
                best = (size, g, x)
            x_warm = x
            if size <= (1 + slack) * K:
                break
        else:
            hi = g
    if best is None:
        raise RuntimeError("threshold bisection found no support of size >= K")
    size, g, x = best
    c = (A.T @ x).cpu().numpy()
    soft = np.sign(c) * np.maximum(np.abs(c) - g, 0.0)
    rows = np.linalg.norm(soft, axis=1)
    keep = np.zeros(layer.n, dtype=bool)
    keep[np.argsort(-rows, kind="stable")[:K]] = True
    keep &= rows > 0
    masks = (soft != 0) & keep[:, None]
    supports = [np.flatnonzero(masks[:, j]) for j in range(m)]
    dead = sum(int(s.size == 0) for s in supports)
    res = refit_block(layer.A, supports, init_scores=x.cpu().numpy(), max_iterations=2000)
    V = np.asarray(res.loadings, dtype=float)
    del A, x, x_warm
    torch.cuda.empty_cache()
    return GPowerFit(V=V, gamma=g, raw_support=size, dead_components=dead, iterations=iters)


# ---------------------------------------------------------------------- dispatch
LOADING_METHODS = ("asum", "asq", "pca", "varimax", "sparsepca")
NEURON_METHODS = (*LOADING_METHODS, "contrast", "lape", "crane", "random")


def select_layer(
    method: str,
    layer: Layer,
    k: int,
    *,
    m: int,
    pca: tuple[np.ndarray, np.ndarray] | None = None,
    pos: np.ndarray | None = None,
    ntok: np.ndarray | None = None,
    rel: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
    gpower: dict[str, Any] | None = None,
    sparsepca: dict[str, Any] | None = None,
    spca_cache: dict[int, tuple[np.ndarray, dict[str, Any]]] | None = None,
    spca_targets: Sequence[int] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Ensembles (L, k) for one method on one layer, plus diagnostics.

    ``spca_cache`` (filled on first use) shares one SparsePCA path across the
    budgets ``spca_targets`` (joint-support sizes).
    """
    K = layer.L * k
    info: dict[str, Any] = {}
    if method in ("pca", "varimax", "asum", "asq") and pca is None:
        pca = pca_loadings(layer, m)
    if method == "contrast":
        return contrast(layer, k), info
    if method == "random":
        return random_ensembles(layer, k, rng or np.random.default_rng(0)), info
    if method == "lape":
        assert pos is not None and ntok is not None
        return lape(pos, ntok, layer.labels, layer.L, k), info
    if method == "crane":
        assert rel is not None
        return crane(rel, layer.labels, layer.L, k), info
    if method == "pca":
        V = largest_loadings(pca[0], K)
    elif method == "varimax":
        V = largest_loadings(varimax(pca[0]), K)
    elif method == "sparsepca":
        cache = spca_cache if spca_cache is not None else {}
        if K not in cache:
            targets = sorted({K, *(spca_targets or ())})
            cache.update(sparse_pca_path(layer, m, targets, **(sparsepca or {})))
        V, info = cache[K]
    elif method in ("asum", "asq"):
        fit = gpower_loadings(
            layer, m, K, method[1:] if method == "asq" else "sum", pca[1], **(gpower or {})
        )
        V = fit.V
        info = {
            "gamma": fit.gamma,
            "raw_support": fit.raw_support,
            "dead_components": fit.dead_components,
            "iterations": int(sum(fit.iterations)),
        }
    else:
        raise ValueError(f"unknown method {method!r}")
    return projected_ensembles(layer, V, k), info


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    """Mean over languages of the Jaccard index of two (L, k) ensemble arrays."""
    out = []
    for x, y in zip(a, b, strict=True):
        sx, sy = set(x.tolist()), set(y.tolist())
        out.append(len(sx & sy) / max(len(sx | sy), 1))
    return float(np.mean(out))


def bootstrap_rows(labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Row indices of a bootstrap resample stratified by language."""
    idx = []
    for j in np.unique(labels):
        rows = np.flatnonzero(labels == j)
        idx.append(rng.choice(rows, size=rows.size, replace=True))
    return np.concatenate(idx)


def unit_counts(layers: Sequence[np.ndarray]) -> int:
    return int(sum(e.size for e in layers))
