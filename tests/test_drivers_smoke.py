"""Smoke tests for the P1 drivers on tiny configurations (no figures)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from facet_bgsp.experiments import e1_corrections, e2_certificate, e2_convergence, e2_local


def _rows(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def test_certificate_matches_closed_form(tmp_path: Path) -> None:
    cfg = {
        "A": [[2.0, 1.0], [1.0, 2.0]],
        "gamma": [1.0, 1.0],
        "period": "pi/2",
        "grid": 20000,
        "figure": False,
    }
    s = e2_certificate.run(cfg, tmp_path)
    assert s["disjoint"]
    assert np.isclose(s["fsq_max_grid"], 11 - 6 * np.sqrt(2), atol=1e-12)
    assert np.isclose(s["fsum_max_grid"], 2.0, atol=1e-12)
    assert np.isclose(s["fsum_at_theta_sq"], 3 - np.sqrt(2), atol=1e-12)
    assert (tmp_path / "numbers.tex").exists() and (tmp_path / "provenance.json").exists()


def test_convergence_has_no_step_violations(tmp_path: Path) -> None:
    cfg = {
        "seed": 1,
        "asafe": {"t0_scale": 1.0, "beta": 0.5, "sigma": 1e-4, "grad_tol": 1e-8, "iterations": 800},
        "settings": [
            {
                "name": "block",
                "m": 2,
                "p": 15,
                "n": 40,
                "k": 5,
                "sv": [6.0, 4.0],
                "noise": 0.2,
                "gamma": 0.4,
                "objectives": ["sq", "sum"],
                "iterations": 150,
                "replicates": 2,
            },
            {
                "name": "single",
                "m": 1,
                "p": 15,
                "n": 40,
                "k": 5,
                "sv": [6.0],
                "noise": 0.2,
                "gamma": 0.4,
                "objectives": ["sq"],
                "iterations": 150,
                "replicates": 1,
            },
            {
                "name": "deadlimit",
                "gamma": [1.0, 1.0],
                "objectives": ["sq"],
                "iterations": 100,
                "replicates": 2,
            },
        ],
        "figure": False,
    }
    macros = e2_convergence.run(cfg, tmp_path)
    assert macros["ConvNonMonotone"] == "0"
    assert macros["ConvStepViolations"] == "0"
    rows = _rows(tmp_path / "e2_convergence.csv")
    assert {r["algorithm"] for r in rows} == {"afull", "asafe"}


def test_local_rates_and_cell_structure(tmp_path: Path) -> None:
    cfg = {
        "seed": 3,
        "single": {
            "p": 20,
            "n": 50,
            "k": 6,
            "sv": [6.0, 4.0],
            "noise": 0.2,
            "gammas": [0.0, 0.3, 0.6],
            "replicates": 2,
            "iterations": 1500,
            "window": 5,
            "rate_window": [1e-11, 1e-4],
            "illustrate": [1, 0],
        },
        "block": {
            "p": 15,
            "n": 40,
            "m": 2,
            "k": 5,
            "sv": [7.0, 5.0],
            "noise": 0.2,
            "gammas": [0.3],
            "replicates": 1,
            "iterations": 1500,
            "rate_window": [1e-10, 1e-4],
        },
        "figure": False,
    }
    macros = e2_local.run(cfg, tmp_path)
    assert macros["LocViolations"] == "0"
    assert macros["LocLocalBranch"] == macros["LocPositiveRuns"]
    rows = [
        r
        for r in _rows(tmp_path / "e2_local.csv")
        if r["setting"] == "single" and float(r["gamma"]) > 0
    ]
    assert all(r["dpsi_pos"] == "True" for r in rows)
    assert float(macros["LocRateMedErr"]) < 1.0


def test_secular_solve_reproduces_fixed_point() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(size=(8, 3))
    q = a @ a.T
    b = 0.3 * a @ np.array([1.0, -1.0, 1.0])
    x, lam = e2_local.secular_solve(q, b)
    if x is not None:
        assert np.allclose((q - lam * np.eye(8)) @ x, b, atol=1e-8)
        ev = np.linalg.eigvalsh(q)
        assert ev[-2] < lam < ev[-1]


def test_corrections_pitprops_part(tmp_path: Path) -> None:
    cfg = {"seed": 1, "iterations": 300, "pitprops": {"m": 3, "cardinalities": [9]}}
    rows = e1_corrections.run_part(cfg, tmp_path, "pitprops")
    assert len(rows) == 2 and {r["model"] for r in rows} == {"sum", "sq"}
    for r in rows:
        assert 0.0 < r["pub_min_norm"] <= 1.0 + 1e-12
        assert r["card"] == 9 or abs(r["card"] - 9) <= 2
