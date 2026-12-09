"""P1 experiment drivers.

Run from the paper root (``papers/p1-bgsp``)::

    python -m facet_bgsp.experiments.e2_certificate
    python -m facet_bgsp.experiments.e2_convergence
    python -m facet_bgsp.experiments.e2_local
    python -m facet_bgsp.experiments.e1_corrections [--part pitprops|planted|zheng:<k>]
    python -m facet_bgsp.export

Each driver reads ``configs/<name>.yaml`` and writes ``runs/<name>/``.
"""
