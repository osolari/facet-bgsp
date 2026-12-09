# facet-bgsp

Companion code for *Polar Ascent for Sparse PCA on the Stiefel Manifold: Exact Models, Finite Identification and Local Rates* (Omid Shams Solari, 2026), version 2.0.0. Archived on Zenodo: version 2.0.0 is [10.5281/zenodo.25027417](https://doi.org/10.5281/zenodo.25027417); [10.5281/zenodo.23460512](https://doi.org/10.5281/zenodo.23460512) covers all versions and resolves to the latest. The estimators are in the [facet-core](https://pypi.org/project/facet-core/) library (import name `facet`); this package holds the experiment drivers, their configurations and smoke tests.

## Install

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'      # facet-core>=0.2.0 from PyPI
pytest -q                    # the E3 smoke test is skipped unless the gpu extra is installed
```

## Layout

- `src/facet_bgsp/experiments/`: one driver per experiment; `configs/`: their YAML files; `tests/`: smoke tests.
- Each driver writes `runs/<driver>/`: a CSV with one row per measured unit, `provenance.json` (commit, library versions, configuration, attempted and skipped counts) and `numbers.tex` (the macros quoted in the paper).
- `results/`: the outputs of the runs behind the paper, as the drivers wrote them to `runs/`: CSVs, `provenance.json`, `numbers.tex` and figures, and for E3 the selected ensembles (`ensembles.npz`, `probe_ensembles.npz`) and per-model tables. The per-layer activation caches and the steering means are left out; the drivers recompute them.
- `python -m facet_bgsp.export` copies the figures and macros into `docs/manuscripts/01_bgsp` in the FACET monorepo (Overleaf project `01_bgsp`), and elsewhere into `manuscript/shared/`. The manuscript source is not part of this repository.

| Paper | Driver |
|---|---|
| Figure 3 (identified cell on the sphere) | `python -m facet_bgsp.trs_sphere` |
| Figure 4 and the numbers of Section 8.1 | `e1_corrections` |
| Figure 5 (disjoint maximiser sets) | `e2_certificate` |
| Figure 6 and the finite-length numbers of Section 8.2 | `e2_convergence` |
| Figure 7 and the identification and rate numbers of Section 8.2 | `e2_local` |
| Figures 9 to 11, Table 2 and the numbers of Section 8.3 | `e3_language_neurons` (GPU) |

Figures 1, 2 and 8 and Table 1 are drawn in TikZ in the manuscript source.

## Reproduce Sections 8.1 and 8.2 (CPU, minutes)

From this directory:

```bash
python -m facet_bgsp.experiments.e2_certificate
python -m facet_bgsp.experiments.e2_convergence
python -m facet_bgsp.experiments.e2_local
python -m facet.datasets.zheng_facs              # once: downloads the 10x matrices, writes data/zheng_facs/
python -m facet_bgsp.experiments.e1_corrections  # or --part pitprops | planted | zheng:<k>
python -m facet_bgsp.trs_sphere
python -m facet_bgsp.export
```

`facet.datasets.zheng_facs` downloads eight FACS-sorted PBMC populations of Zheng et al. (2017) from the 10x Genomics CDN and preprocesses them into the 15,993 x 2000 matrix used in Section 8.1 (`data/zheng_facs/_cache_zheng_facs_preprocessed.npz`, the path in `configs/e1_corrections.yaml`). Without the cache, E1 runs on Pitprops and the planted data only. In the FACET monorepo `data/zheng_facs` links to the copy built for P7.

The macros agree to the last printed digit across platforms, except two counts taken at floating-point resolution in `e2_convergence` (`ConvSafeItersMax`, `ConvStepResolution`), which depend on the BLAS and CPU: the paper's values come from arm64 (1660 and 23); an x86_64 run gave 1659 and 8.

## E3 (GPU)

Language-specific neuron ensembles in Gemma-2-2B, BLOOM-1b7, Qwen3-1.7B-Base and XGLM-1.7B (manuscript Section `sec:e3`; configuration `configs/e3_language_neurons.yaml`).

```bash
pip install -e '.[gpu]'
huggingface-cli login                   # FLORES+ and Gemma-2 are gated: accept both licences first
python -m facet_bgsp.experiments.e3_language_neurons --model gemma2_2b --stage all
python -m facet_bgsp.experiments.e3_language_neurons --model bloom_1b7 --stage all
python -m facet_bgsp.experiments.e3_language_neurons --model qwen3_1b7 --stage all
python -m facet_bgsp.experiments.e3_language_neurons --model xglm_1b7 --stage all
python -m facet_bgsp.experiments.e3_language_neurons --stage summarise
python -m facet_bgsp.export             # copies the E3 figure and macros into the manuscript
```

Stages (`extract`, `select`, `evaluate`, `steer`, `probe`) are resumable and can be run one at a time with `--stage <name>`. Outputs go to `runs/e3_language_neurons/<model>/`; the per-layer caches under `cache/` take about 30 GB for Gemma-2-2B. `probe` extracts statistics on the evaluation split, repeats the selection with timers (`timing.csv`, `cost.csv`; the repeated ensembles are checked against `ensembles.npz`) and fits held-out language-identification probes on the selected units (`probe.csv`); for models already run it needs only the `cache/select` statistics. Qwen-Scope SAE statistics take about 28 GB for Qwen3-1.7B. `summarise` writes `e3_language_neurons.csv` (one row per model, budget and method, with 95% bootstrap intervals), `e3_language_neurons_probe.csv`, `e3_language_neurons_cost.csv`, `numbers.tex` and the figures (selectivity, LangSpec-F1, language identification, and a one-row version for the slides).

`pytest tests/test_e3_smoke.py` runs every stage on tiny random models on a CPU (needs the `gpu` extra installed).
