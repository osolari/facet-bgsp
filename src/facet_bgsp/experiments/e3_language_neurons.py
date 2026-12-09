"""E3: language-specific neuron ensembles (P1 Section sec:e3). Needs a GPU.

How do the models store language identity in their MLP neurons? A joint sparse
estimate with orthogonal scores (A-SUM, A-SQ; ``m = L - 1`` components for ``L``
languages) is compared with per-language rankings, loadings and SAE latents at
matched cardinality. A-SUM and A-SQ are run on two designs: the ``L x n`` matrix
of language means (``asum_between``, ``asq_between``; rank ``L - 1``) and the
sentence-level matrix (``asum``, ``asq``).

Stages (resumable; each writes under ``runs/e3_language_neurons/<model>/``):

``extract``
    Per-sentence MLP-neuron statistics on the FLORES+ selection split (``dev``):
    mean activation, active-token counts (LAPE), gradient-times-activation
    relevance (CRANE-style) and, where the config names one, SAE latent means
    (Gemma Scope MLP-output SAEs; Qwen-Scope residual-stream SAEs).
``select``
    For every layer, method and budget ``k``: ``k`` neurons per language
    (:mod:`facet_bgsp.experiments._select`). Bootstrap support stability.
``evaluate``
    On the evaluation split (``devtest``): per-sentence NLL and next-token
    accuracy with each language's ensemble zeroed in every layer.
``steer``
    Ensemble clamped to its language's mean activation while continuing
    English (French for the English ensemble) prompts; output language by langid.
``probe``
    Statistics on the evaluation split; per layer, method and probe budget, a
    multinomial logistic regression on the selected units fitted on the selection
    split and scored on the evaluation split (language identification). Selection
    is repeated with timers (shared preprocessing timed once and charged to every
    method that uses it); the repeated ensembles are checked against
    ``ensembles.npz``, which stays authoritative for the evaluation budgets.
``summarise``
    Across models: selectivity, LangSpec-F1, steering success, stability, 95%
    bootstrap intervals, differences against A-SUM and A-SQ, ensemble overlap,
    off-target damage by script, activity on other languages, probe accuracy,
    selection time, SAE parameter counts, ``numbers.tex`` and the figures.

Run from ``papers/p1-bgsp``::

    python -m facet_bgsp.experiments.e3_language_neurons --model gemma2_2b --stage all
    python -m facet_bgsp.experiments.e3_language_neurons --model bloom_1b7 --stage all
    python -m facet_bgsp.experiments.e3_language_neurons --model gemma2_2b --stage probe
    python -m facet_bgsp.experiments.e3_language_neurons --stage summarise

Selectivity of the ensemble of language ``l`` is the mean increase in
per-sentence NLL on language ``l`` minus the mean, over the other languages, of
their mean increase; a method's selectivity is the average over ``l``.
LangSpec-F1 (Le and Li 2026) is computed from next-token accuracy.
"""

from __future__ import annotations

import argparse
import functools
import json
import platform
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from facet_bgsp.experiments import _select as sel
from facet_bgsp.experiments._core import PAPER_ROOT, write_csv, write_numbers, write_provenance
from facet_bgsp.experiments._flores import flatten, lid_code, load_parallel

NAME = "e3_language_neurons"
STAGES = ("extract", "select", "evaluate", "steer", "probe")
EPS = 1e-9
LABELS = {
    "asum": "A-SUM, sentences",
    "asq": "A-SQ, sentences",
    "pca": "PCA loadings",
    "varimax": "varimax loadings",
    "sparsepca": "SparsePCA",
    "contrast": "mean contrast",
    "lape": "LAPE",
    "crane": "relevance (CRANE-style)",
    "random": "random",
    "sae": "SAE latents",
    "asum_between": "A-SUM, language means",
    "asq_between": "A-SQ, language means",
}
TAGS = {
    "asum": "Asum",
    "asq": "Asq",
    "pca": "Pca",
    "varimax": "Varimax",
    "sparsepca": "Sparsepca",
    "contrast": "Contrast",
    "lape": "Lape",
    "crane": "Crane",
    "random": "Random",
    "sae": "Sae",
    "asum_between": "Asumb",
    "asq_between": "Asqb",
}
# A-SUM and A-SQ on the language-mean matrix (rank L - 1, so the m = L - 1 components
# span the language contrasts) and on the sentence-level matrix.
BLOCK = ("asum_between", "asq_between", "asum", "asq")
SENTENCE = ("asum", "asq")  # drawn with squares
# Shared preprocessing each method uses (timed once per layer, charged to each user).
DEPS = {
    "asum": ("standardise", "pca"),
    "asq": ("standardise", "pca"),
    "pca": ("standardise", "pca"),
    "varimax": ("standardise", "pca"),
    "sparsepca": ("standardise",),
    "contrast": ("standardise",),
    "random": ("standardise",),
    "lape": (),
    "crane": (),
    "asum_between": ("between", "pca_between"),
    "asq_between": ("between", "pca_between"),
    "sae": ("sae_standardise",),
}
WORDS = {1: "One", 2: "Two", 3: "Three", 4: "Four", 8: "Eight", 16: "Sixteen", 32: "Thirtytwo"}
# Public SAEs exist only for the gated models (Gemma Scope, Qwen-Scope).
NO_SAE = "no public SAE"
PROBE_SHOWN = ("asum_between", "asq_between", "asum", "contrast", "lape", "sae", "random")
COLORS = {
    "asum": "steelblue",
    "asq": "crimson",
    "asum_between": "steelblue",
    "asq_between": "crimson",
    "contrast": "forestgreen",
    "lape": "goldenrod",
    "sae": "black",
    "random": "black",
}


# ------------------------------------------------------------------------ helpers
def _json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    )


def _layer_list(spec: Any, n_layers: int) -> list[int]:
    if spec in (None, "all"):
        return list(range(n_layers))
    if isinstance(spec, str) and spec.startswith("every"):
        step = int(spec[5:])
        return sorted(set(range(0, n_layers, step)) | {n_layers - 1})
    return [int(ly) for ly in spec]


def _methods(cfg: Mapping[str, Any], mcfg: Mapping[str, Any]) -> list[str]:
    out = list(cfg["methods"])
    if "sae" in out and not mcfg.get("sae"):
        out.remove("sae")
    return out


def _texts(
    cfg: Mapping[str, Any], split: str, per_language: int | None
) -> tuple[list[str], np.ndarray]:
    d = cfg["data"]
    if "inline" in d:  # tests
        texts = {c: list(d["inline"][split][c])[:per_language] for c in cfg["languages"]}
    else:
        local = d.get("local_dir")
        texts = load_parallel(
            cfg["languages"],
            split,
            source=d.get("source", "hf"),
            dataset=d.get("dataset", "openlanguagedata/flores_plus"),
            local_dir=(PAPER_ROOT / local) if local else None,
            per_language=per_language,
        )
    s, lab = flatten(texts)
    return s, np.asarray(lab, dtype=int)


def _load(
    mcfg: Mapping[str, Any], cfg: Mapping[str, Any], handles: dict[str, Any]
) -> tuple[Any, Any]:
    if "model" not in handles:
        from facet_bgsp.experiments._lm import load_model

        rt = cfg["runtime"]
        handles["model"], handles["tok"] = load_model(
            mcfg["name"],
            dtype=rt.get("dtype", "bfloat16"),
            device=rt["device"],
            attn_implementation=rt.get("attn_implementation", "eager"),
        )
        handles["_loaded"] = True
    return handles["model"], handles["tok"]


def _saes(
    mcfg: Mapping[str, Any], cfg: Mapping[str, Any], layers: Sequence[int], handles: dict[str, Any]
) -> Any:
    if "saes" not in handles:
        from facet_bgsp.experiments._lm import load_gemma_scope, load_qwen_scope

        s = mcfg["sae"]
        # Load on CPU; _move_saes moves them to GPU before evaluate/steer.
        fmt = s.get("format", "gemma_scope")
        if fmt == "gemma_scope":
            handles["saes"] = load_gemma_scope(
                layers,
                repo=s["repo"],
                width=str(s.get("width", "16k")),
                target_l0=float(s.get("target_l0", 100)),
                device="cpu",
            )
        elif fmt == "qwen_scope":
            handles["saes"] = load_qwen_scope(
                layers, repo=s["repo"], k=int(s.get("k", 100)), device="cpu"
            )
        else:
            raise ValueError(f"unknown SAE format {fmt!r}")
    return handles["saes"]


def _move_saes(saes: Any, device: str) -> None:
    for sae in saes.values():
        for attr in sae.tensors:
            setattr(sae, attr, getattr(sae, attr).to(device))


# ------------------------------------------------------------------------ extract
def stage_extract(
    cfg: Mapping[str, Any], mcfg: Mapping[str, Any], out: Path, handles: dict[str, Any]
) -> None:
    import torch

    from facet_bgsp.experiments._lm import (
        arch_for,
        decoder_layers,
        extract_statistics,
        neuron_count,
        sae_explained_variance,
    )

    meta_path = out / "meta.json"
    texts, labels = _texts(cfg, cfg["data"]["select_split"], cfg["data"].get("select_per_language"))
    model, tok = _load(mcfg, cfg, handles)
    arch = arch_for(model)
    rt = cfg["runtime"]
    layers = _layer_list(cfg.get("layers", "all"), len(decoder_layers(model, arch)))
    methods = _methods(cfg, mcfg)
    meta: dict[str, Any] = {
        "model": mcfg["name"],
        "model_type": model.config.model_type,
        "layers": layers,
        "n_layers_total": len(decoder_layers(model, arch)),
        "neurons": neuron_count(model, arch),
        "languages": list(cfg["languages"]),
        "select_sentences": len(texts),
        "torch": torch.__version__,
    }
    saes, hook = None, None
    if "sae" in methods:
        saes = _saes(mcfg, cfg, layers, handles)
        rng = np.random.default_rng(int(cfg["seed"]))
        probe = [texts[i] for i in rng.choice(len(texts), size=min(64, len(texts)), replace=False)]
        fve = sae_explained_variance(
            model, tok, arch, saes, probe, max_length=rt["max_length"], device=rt["device"]
        )
        med = {h: float(np.median(list(v.values()))) for h, v in fve.items()}
        hook = max(med, key=med.get)
        if med[hook] < float(mcfg["sae"].get("min_fve", 0.3)):
            raise RuntimeError(f"SAE reconstruction too poor at every hook point: {med}")
        meta.update(
            sae_hook=hook, sae_fve=fve, sae_sources={ly: s.source for ly, s in saes.items()}
        )
    extract_statistics(
        model,
        tok,
        arch,
        texts,
        layers,
        out / "cache/select",
        batch_size=int(rt["relevance_batch_size"] if "crane" in methods else rt["batch_size"]),
        max_length=int(rt["max_length"]),
        relevance="crane" in methods,
        device=rt["device"],
        saes=saes,
        sae_hook=hook,
    )
    np.save(out / "cache/select/labels.npy", labels)
    _json(meta_path, meta)


# ------------------------------------------------------------------------- select
def _layer_inputs(
    cache: Path, ly: int, labels: np.ndarray, L: int, methods: Sequence[str]
) -> dict[str, Any]:
    act = np.load(cache / f"act_L{ly}.npy", mmap_mode="r")
    a = np.asarray(act, dtype=np.float64)
    if not np.isfinite(a).all():
        raise RuntimeError(f"non-finite activations in layer {ly} (float16 overflow?)")
    d: dict[str, Any] = {"act": a}
    d["pos"] = np.asarray(np.load(cache / f"pos_L{ly}.npy", mmap_mode="r"))
    d["ntok"] = np.load(cache / "ntok.npy")
    if "crane" in methods:
        d["rel"] = np.asarray(np.load(cache / f"rel_L{ly}.npy", mmap_mode="r"), dtype=np.float64)
    if "sae" in methods:
        d["sae"] = np.asarray(np.load(cache / f"sae_L{ly}.npy", mmap_mode="r"), dtype=np.float64)
    return d


def _select_one(
    method: str,
    d: Mapping[str, Any],
    rows: np.ndarray,
    labels: np.ndarray,
    L: int,
    k: int,
    cfg: Mapping[str, Any],
    rng: np.random.Generator,
    cache: dict[str, Any],
    budgets: Sequence[int] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """``budgets``: the budgets sharing one SparsePCA path (default ``cfg["budgets"]``)."""
    lab = labels[rows]
    group = [int(b) for b in (cfg["budgets"] if budgets is None else budgets)]
    if method.endswith("_between"):
        if "between" not in cache:
            cache["between"] = sel.between_layer(d["act"][rows], lab, L)
            cache["pca_between"] = sel.pca_loadings(cache["between"], L - 1, seed=int(cfg["seed"]))
        return sel.select_layer(
            method.removesuffix("_between"),
            cache["between"],
            k,
            m=L - 1,
            pca=cache["pca_between"],
            gpower=cfg.get("gpower"),
        )
    if method == "sae":
        if "sae_layer" not in cache:
            cache["sae_layer"] = sel.standardise(d["sae"][rows], lab, L)
        return sel.contrast(cache["sae_layer"], k), {}
    if "layer" not in cache:
        cache["layer"] = sel.standardise(d["act"][rows], lab, L)
    layer = cache["layer"]
    m = L - 1
    if method in ("asum", "asq", "pca", "varimax") and "pca" not in cache:
        cache["pca"] = sel.pca_loadings(layer, m, seed=int(cfg["seed"]))
    return sel.select_layer(
        method,
        layer,
        k,
        m=m,
        pca=cache.get("pca"),
        pos=d["pos"][rows],
        ntok=d["ntok"][rows],
        rel=d["rel"][rows] if "rel" in d else None,
        rng=rng,
        gpower=cfg.get("gpower"),
        sparsepca=cfg.get("sparsepca"),
        spca_cache=cache.setdefault("spca" if budgets is None else f"spca{group}", {}),
        spca_targets=[L * b for b in group],
    )


def stage_select(cfg: Mapping[str, Any], mcfg: Mapping[str, Any], out: Path) -> None:
    meta = json.loads((out / "meta.json").read_text())
    cache_dir = out / "cache/select"
    labels = np.load(cache_dir / "labels.npy")
    L = len(cfg["languages"])
    layers = meta["layers"]
    methods = _methods(cfg, mcfg)
    budgets = [int(k) for k in cfg["budgets"]]
    seed = int(cfg["seed"])
    ens: dict[str, list[np.ndarray]] = {f"{mt}_k{k}": [] for mt in methods for k in budgets}
    diag: list[dict[str, Any]] = []
    means: dict[str, list[np.ndarray]] = {"neuron": [], "sae": []}
    all_rows = np.arange(labels.size)
    for ly in layers:
        d = _layer_inputs(cache_dir, ly, labels, L, methods)
        w = d["ntok"].astype(np.float64)
        for unit in ("neuron", "sae"):
            if unit == "sae" and "sae" not in d:
                continue
            x = d["act"] if unit == "neuron" else d["sae"]
            means[unit].append(
                np.stack(
                    [
                        (x[labels == j] * w[labels == j, None]).sum(0)
                        / max(w[labels == j].sum(), 1.0)
                        for j in range(L)
                    ]
                ).astype(np.float32)
            )
        cache: dict[str, Any] = {}
        for mt in methods:
            for k in budgets:
                rng = np.random.default_rng([seed, ly, k])
                e, info = _select_one(mt, d, all_rows, labels, L, k, cfg, rng, cache)
                ens[f"{mt}_k{k}"].append(e)
                diag.append({"layer": ly, "method": mt, "k": k, **info})
        print(f"[select] layer {ly} done", flush=True)
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass
    np.savez(out / "ensembles.npz", **{key: np.stack(v) for key, v in ens.items()})
    np.savez(out / "steer_means.npz", **{u: np.stack(v) for u, v in means.items() if v})
    write_csv(out / "selection.csv", diag)

    st = cfg.get("stability") or {}
    stab_rows: list[dict[str, Any]] = []
    if int(st.get("resamples", 0)) > 0:
        s_layers = [
            ly
            for ly in _layer_list(st.get("layers", "all"), meta["n_layers_total"])
            if ly in layers
        ]
        s_methods = [mt for mt in st.get("methods", methods) if mt in methods and mt != "random"]
        s_budgets = [int(k) for k in st.get("budgets", budgets)]
        for ly in s_layers:
            d = _layer_inputs(cache_dir, ly, labels, L, methods)
            li = layers.index(ly)
            boot = np.random.default_rng([seed, 7, ly])
            for b in range(int(st["resamples"])):
                rows = sel.bootstrap_rows(labels, boot)
                cache = {}
                for mt in s_methods:
                    for k in s_budgets:
                        e, _ = _select_one(
                            mt, d, rows, labels, L, k, cfg, np.random.default_rng(0), cache
                        )
                        stab_rows.append(
                            {
                                "layer": ly,
                                "method": mt,
                                "k": k,
                                "resample": b,
                                "jaccard": sel.jaccard(e, ens[f"{mt}_k{k}"][li]),
                            }
                        )
            print(f"[stability] layer {ly} done", flush=True)
    write_csv(out / "stability.csv", stab_rows)


# ----------------------------------------------------------------------- evaluate
def _plan(
    ens: np.ndarray, layers: Sequence[int], lang: int, device: str, values: np.ndarray | None = None
) -> dict[int, Any]:
    import torch

    plan = {}
    for li, ly in enumerate(layers):
        idx = torch.as_tensor(ens[li, lang], dtype=torch.long, device=device)
        vals = (
            None
            if values is None
            else torch.as_tensor(values[li, lang, ens[li, lang]], device=device)
        )
        plan[ly] = (idx, vals)
    return plan


def _patch(
    method: str,
    model: Any,
    arch: Any,
    plan: dict[int, Any],
    meta: Mapping[str, Any],
    handles: dict[str, Any],
) -> Any:
    from facet_bgsp.experiments._lm import neuron_patch, sae_patch

    if method == "sae":
        return sae_patch(model, arch, handles["saes"], meta["sae_hook"], plan)
    return neuron_patch(model, arch, plan)


def stage_evaluate(
    cfg: Mapping[str, Any], mcfg: Mapping[str, Any], out: Path, handles: dict[str, Any]
) -> None:
    from facet_bgsp.experiments._lm import arch_for, sentence_scores

    meta = json.loads((out / "meta.json").read_text())
    texts, labels = _texts(cfg, cfg["data"]["eval_split"], cfg["data"].get("eval_per_language"))
    model, tok = _load(mcfg, cfg, handles)
    arch = arch_for(model)
    rt = cfg["runtime"]
    kw = dict(
        batch_size=int(rt["eval_batch_size"]), max_length=int(rt["max_length"]), device=rt["device"]
    )
    ev = out / "cache/eval"
    ev.mkdir(parents=True, exist_ok=True)
    np.save(ev / "labels.npy", labels)
    if not (ev / "base.npz").exists():
        nll, acc, cnt = sentence_scores(model, tok, texts, **kw)
        np.savez(ev / "base.npz", nll=nll, acc=acc, cnt=cnt)
    ens = np.load(out / "ensembles.npz")
    methods = _methods(cfg, mcfg)
    L = len(cfg["languages"])
    for k in cfg["budgets"]:
        for mt in methods:
            path = ev / f"{mt}_k{k}.npz"
            if path.exists():
                continue
            # SAE method needs SAEs on GPU; all others keep them on CPU to save VRAM.
            # Also use a smaller batch for SAE to fit logits within headroom.
            if mt == "sae" and "sae" in methods:
                _move_saes(_saes(mcfg, cfg, meta["layers"], handles), rt["device"])
                eval_kw = {**kw, "batch_size": 1}
            else:
                if "saes" in handles:
                    _move_saes(handles["saes"], "cpu")
                eval_kw = kw
            e = ens[f"{mt}_k{k}"]
            nll = np.zeros((L, len(texts)))
            acc = np.zeros((L, len(texts)))
            for j in range(L):
                with _patch(
                    mt, model, arch, _plan(e, meta["layers"], j, rt["device"]), meta, handles
                ):
                    nll[j], acc[j], _ = sentence_scores(model, tok, texts, **eval_kw)
            np.savez(path, nll=nll, acc=acc)
            print(f"[evaluate] {mt} k={k} done", flush=True)


# -------------------------------------------------------------------------- steer
def _prompts(cfg: Mapping[str, Any], code: str) -> list[str]:
    st = cfg["steering"]
    d = dict(cfg)
    d["languages"] = [code]
    texts, _ = _texts(d, cfg["data"]["eval_split"], int(st["prompts"]))
    w = int(st["prompt_words"])
    return [" ".join(t.split()[:w]) for t in texts]


@functools.lru_cache(maxsize=4)
def _identifier(codes: tuple[str, ...]) -> Any:
    from langid.langid import LanguageIdentifier, model

    ident = LanguageIdentifier.from_modelstring(model, norm_probs=False)
    ident.set_languages(sorted({lid_code(c) for c in codes}))
    return ident


def _lid(texts: Sequence[str], codes: Sequence[str]) -> list[str]:
    ident = _identifier(tuple(codes))
    return [ident.classify(t)[0] if t.strip() else "" for t in texts]


def stage_steer(
    cfg: Mapping[str, Any], mcfg: Mapping[str, Any], out: Path, handles: dict[str, Any]
) -> None:
    from facet_bgsp.experiments._lm import arch_for, generate

    meta = json.loads((out / "meta.json").read_text())
    st = cfg["steering"]
    model, tok = _load(mcfg, cfg, handles)
    arch = arch_for(model)
    rt = cfg["runtime"]
    langs = list(cfg["languages"])
    gen_kw = dict(
        max_new_tokens=int(st["max_new_tokens"]),
        batch_size=int(st["batch_size"]),
        device=rt["device"],
    )
    sources = {c: (st["alt_source"] if c == st["source"] else st["source"]) for c in langs}
    prompts = {s: _prompts(cfg, s) for s in set(sources.values())}
    sd = out / "cache/steer"
    sd.mkdir(parents=True, exist_ok=True)
    if not (sd / "base.json").exists():
        base = {s: _lid(generate(model, tok, p, **gen_kw), langs) for s, p in prompts.items()}
        _json(sd / "base.json", base)
    ens = np.load(out / "ensembles.npz")
    means = np.load(out / "steer_means.npz")
    methods = _methods(cfg, mcfg)
    if "sae" in methods:
        _move_saes(_saes(mcfg, cfg, meta["layers"], handles), rt["device"])
    scale = float(st.get("scale", 1.0))
    for k in cfg["budgets"]:
        for mt in methods:
            path = sd / f"{mt}_k{k}.json"
            if path.exists():
                continue
            vals = means["sae" if mt == "sae" else "neuron"] * scale
            res: dict[str, Any] = {}
            for j, code in enumerate(langs):
                plan = _plan(ens[f"{mt}_k{k}"], meta["layers"], j, rt["device"], values=vals)
                with _patch(mt, model, arch, plan, meta, handles):
                    outs = generate(model, tok, prompts[sources[code]], **gen_kw)
                res[code] = {
                    "source": sources[code],
                    "lid": _lid(outs, langs),
                    "examples": outs[:3],
                }
            _json(path, res)
            print(f"[steer] {mt} k={k} done", flush=True)


# -------------------------------------------------------------------------- probe
def stage_probe_extract(
    cfg: Mapping[str, Any], mcfg: Mapping[str, Any], out: Path, handles: dict[str, Any]
) -> None:
    """Statistics on the evaluation split for the probe (and SAE parameter counts)."""
    from facet_bgsp.experiments._lm import arch_for, extract_statistics

    pd = out / "cache/probe"
    if (pd / "done.json").exists():
        return
    meta = json.loads((out / "meta.json").read_text())
    texts, labels = _texts(cfg, cfg["data"]["eval_split"], cfg["data"].get("eval_per_language"))
    model, tok = _load(mcfg, cfg, handles)
    rt = cfg["runtime"]
    saes = None
    pmeta: dict[str, Any] = {}
    if "sae" in _methods(cfg, mcfg):
        saes = _saes(mcfg, cfg, meta["layers"], handles)
        _move_saes(saes, "cpu")
        pmeta["sae_parameters"] = {ly: s.n_parameters for ly, s in saes.items()}
    extract_statistics(
        model,
        tok,
        arch_for(model),
        texts,
        meta["layers"],
        pd,
        batch_size=int(rt["batch_size"]),
        max_length=int(rt["max_length"]),
        relevance=False,
        device=rt["device"],
        saes=saes,
        sae_hook=meta.get("sae_hook"),
    )
    np.save(pd / "labels.npy", labels)
    _json(out / "probe_meta.json", pmeta)


def _prep(
    d: Mapping[str, Any], labels: np.ndarray, L: int, cfg: Mapping[str, Any], needed: set[str]
):
    """Shared per-layer inputs of :func:`_select_one`, each timed (seconds)."""
    cache: dict[str, Any] = {}
    secs: dict[str, float] = {}
    seed = int(cfg["seed"])
    steps = (
        ("standardise", "layer", lambda: sel.standardise(d["act"], labels, L)),
        ("pca", "pca", lambda: sel.pca_loadings(cache["layer"], L - 1, seed=seed)),
        ("between", "between", lambda: sel.between_layer(d["act"], labels, L)),
        (
            "pca_between",
            "pca_between",
            lambda: sel.pca_loadings(cache["between"], L - 1, seed=seed),
        ),
        ("sae_standardise", "sae_layer", lambda: sel.standardise(d["sae"], labels, L)),
    )
    for name, key, fn in steps:
        if name in needed:
            t0 = time.perf_counter()
            cache[key] = fn()
            secs[name] = time.perf_counter() - t0
    return cache, secs


def stage_probe_fit(cfg: Mapping[str, Any], mcfg: Mapping[str, Any], out: Path) -> None:
    """Timed re-selection, probe ensembles and held-out language-identification probes."""
    from sklearn.linear_model import LogisticRegression

    meta = json.loads((out / "meta.json").read_text())
    pc = cfg.get("probe") or {}
    sd, pd = out / "cache/select", out / "cache/probe"
    if not (sd / "done.json").exists():
        raise FileNotFoundError(f"{sd} is incomplete: run --stage extract first")
    tr_lab, te_lab = np.load(sd / "labels.npy"), np.load(pd / "labels.npy")
    L = len(cfg["languages"])
    layers = meta["layers"]
    methods = _methods(cfg, mcfg)
    budgets = [int(k) for k in cfg["budgets"]]
    pbud = [int(k) for k in pc.get("budgets", budgets)]
    extra = [k for k in pbud if k not in budgets]
    seed = int(cfg["seed"])
    saved = np.load(out / "ensembles.npz")
    all_rows = np.arange(tr_lab.size)
    needed = {p for mt in methods for p in DEPS[mt]}
    ens: dict[str, list[np.ndarray]] = {f"{mt}_k{k}": [] for mt in methods for k in pbud}
    timing: list[dict[str, Any]] = []
    cost: list[dict[str, Any]] = []
    match: dict[str, list[float]] = {}
    if not (out / "probe_ensembles.npz").exists():
        for li, ly in enumerate(layers):
            d = _layer_inputs(sd, ly, tr_lab, L, methods)
            cache, prep = _prep(d, tr_lab, L, cfg, needed)
            timing += [
                {"layer": ly, "method": f"prep:{n}", "k": 0, "seconds": v} for n, v in prep.items()
            ]
            for mt in methods:
                total = sum(prep[p] for p in DEPS[mt])
                for k in (*budgets, *extra):
                    group = None if k in budgets else extra
                    rng = np.random.default_rng([seed, ly, k])
                    t0 = time.perf_counter()
                    e, _ = _select_one(mt, d, all_rows, tr_lab, L, k, cfg, rng, cache, group)
                    dt = time.perf_counter() - t0
                    timing.append({"layer": ly, "method": mt, "k": k, "seconds": dt})
                    if k in budgets:
                        total += dt
                        ref = saved[f"{mt}_k{k}"][li]
                        same = [
                            set(a.tolist()) == set(b.tolist()) for a, b in zip(e, ref, strict=True)
                        ]
                        match.setdefault(mt, []).append(float(np.mean(same)))
                    if k in pbud:
                        ens[f"{mt}_k{k}"].append(saved[f"{mt}_k{k}"][li] if k in budgets else e)
                cost.append({"layer": ly, "method": mt, "seconds": total})
            print(f"[probe] layer {ly} timed", flush=True)
        np.savez(out / "probe_ensembles.npz", **{key: np.stack(v) for key, v in ens.items()})
        write_csv(out / "timing.csv", timing)
        write_csv(out / "cost.csv", cost)
        pm = (
            json.loads((out / "probe_meta.json").read_text())
            if (out / "probe_meta.json").exists()
            else {}
        )
        pm["reselection_match"] = {mt: float(np.mean(v)) for mt, v in match.items()}
        _json(out / "probe_meta.json", pm)
    pens = np.load(out / "probe_ensembles.npz")
    C, iters = float(pc.get("C", 1.0)), int(pc.get("max_iter", 2000))
    rows: list[dict[str, Any]] = []
    for li, ly in enumerate(layers):
        X = {"neuron": (np.load(sd / f"act_L{ly}.npy"), np.load(pd / f"act_L{ly}.npy"))}
        if "sae" in methods:
            X["sae"] = (np.load(sd / f"sae_L{ly}.npy"), np.load(pd / f"sae_L{ly}.npy"))
        for mt in methods:
            tr, te = X["sae" if mt == "sae" else "neuron"]
            for k in pbud:
                S = np.unique(pens[f"{mt}_k{k}"][li].ravel())
                a, b = tr[:, S].astype(np.float64), te[:, S].astype(np.float64)
                mu, sdv = a.mean(0), a.std(0)
                sdv[sdv < 1e-8] = 1.0
                clf = LogisticRegression(C=C, max_iter=iters).fit((a - mu) / sdv, tr_lab)
                acc = float(np.mean(clf.predict((b - mu) / sdv) == te_lab))
                rows.append({"layer": ly, "method": mt, "k": k, "units": int(S.size), "acc": acc})
        print(f"[probe] layer {ly} fitted", flush=True)
    write_csv(out / "probe.csv", rows)


# ---------------------------------------------------------------------- summarise
def _weights(labels: np.ndarray, B: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Per language, bootstrap weights of shape (B+1, n_l); row 0 is the identity."""
    out = []
    for lang in np.unique(labels):
        n = int(np.sum(labels == lang))
        w = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1.0 / n), size=B)]) / n
        out.append(w)
    return out


def _lang_means(x: np.ndarray, labels: np.ndarray, W: Sequence[np.ndarray]) -> np.ndarray:
    """``x`` (..., N) -> (..., L_eval, B+1) resampled language means."""
    cols = [x[..., labels == lang] @ w.T for lang, w in zip(np.unique(labels), W, strict=True)]
    return np.stack(cols, axis=-2)


def _metrics(
    base: Mapping[str, np.ndarray],
    abl: Mapping[str, np.ndarray],
    labels: np.ndarray,
    W: Sequence[np.ndarray],
) -> dict[str, np.ndarray]:
    """Bootstrap draws (B+1,) of selectivity, target/other NLL increase, LangSpec-F1."""
    L = abl["nll"].shape[0]
    M = _lang_means(abl["nll"] - base["nll"][None], labels, W)  # (L, L, B+1)
    diag = M[np.arange(L), np.arange(L)]  # (L, B+1)
    off = (M.sum(1) - diag) / (L - 1)
    S = _lang_means(base["acc"], labels, W)  # (L, B+1)
    Ab = _lang_means(abl["acc"], labels, W)  # (L, L, B+1)
    drop = np.maximum(S[None] - Ab, 0.0)
    dt = drop[np.arange(L), np.arange(L)]
    other = np.where(np.eye(L, dtype=bool)[..., None], -np.inf, drop).max(1)
    P = dt / (dt + other + EPS)
    R = dt / (S + EPS)
    F1 = 2 * P * R / (P + R + EPS)
    return {
        "selectivity": (diag - off).mean(0),
        "target": diag.mean(0),
        "other": off.mean(0),
        "f1": F1.mean(0),
    }


def _ci(draws: np.ndarray) -> tuple[float, float, float]:
    lo, hi = np.quantile(draws[1:], [0.025, 0.975])
    return float(draws[0]), float(lo), float(hi)


def _steer_draws(res: Mapping[str, Any], B: int, rng: np.random.Generator) -> np.ndarray:
    rates = []
    for code, r in res.items():
        hit = np.array([p == lid_code(code) for p in r["lid"]], dtype=float)
        idx = rng.integers(0, hit.size, size=(B, hit.size))
        rates.append(np.concatenate([[hit.mean()], hit[idx].mean(1)]))
    return np.mean(rates, axis=0)


def _structure(
    md: Path,
    mt: str,
    k: int,
    labels: np.ndarray,
    base: Mapping[str, np.ndarray],
    scripts: Sequence[str],
) -> dict[str, float]:
    """Ensemble overlap, off-target damage by script and activity elsewhere.

    ``overlap``: mean over language pairs and layers of the share of one language's
    ensemble that is also in the other's (``overlap_script``: pairs with the same
    script). ``off_same`` / ``off_cross``: mean NLL increase on other languages of the
    same / another script. ``activity``: median over units of the mean absolute
    activation on the other languages divided by that on the target language
    (token-level language means; neurons, or SAE latents for ``sae``).
    """
    ens = np.load(md / "ensembles.npz")[f"{mt}_k{k}"]  # (layers, L, k)
    d = np.load(md / f"cache/eval/{mt}_k{k}.npz")["nll"]
    L = ens.shape[1]
    M = np.array(
        [
            [(d[j][labels == q] - base["nll"][labels == q]).mean() for q in range(L)]
            for j in range(L)
        ]
    )
    same = [M[j, q] for j in range(L) for q in range(L) if j != q and scripts[j] == scripts[q]]
    cross = [M[j, q] for j in range(L) for q in range(L) if scripts[j] != scripts[q]]
    ov, ov_s = [], []
    for ly in range(ens.shape[0]):
        sets = [set(ens[ly, j].tolist()) for j in range(L)]
        for j in range(L):
            for q in range(L):
                if j != q:
                    share = len(sets[j] & sets[q]) / len(sets[j])
                    ov.append(share)
                    if scripts[j] == scripts[q]:
                        ov_s.append(share)
    out = {
        "overlap": float(np.mean(ov)),
        "overlap_script": float(np.mean(ov_s)) if ov_s else float("nan"),
        "off_same": float(np.mean(same)) if same else float("nan"),
        "off_cross": float(np.mean(cross)) if cross else float("nan"),
    }
    sm = md / "steer_means.npz"
    if sm.exists():
        means = np.load(sm)
        unit = "sae" if mt == "sae" else "neuron"
        if unit in means.files:
            A = means[unit]
            ratios = []
            for ly in range(ens.shape[0]):
                for j in range(L):
                    u = ens[ly, j]
                    tgt = np.abs(A[ly, j, u])
                    oth = np.abs(np.delete(A[ly][:, u], j, axis=0)).mean(0)
                    ratios.append(np.median(oth / np.maximum(tgt, 1e-12)))
            out["activity"] = float(np.median(ratios))
    return out


def summarise(cfg: Mapping[str, Any], out: Path) -> list[dict[str, Any]]:
    """Per model, budget and method: metrics with 95% bootstrap intervals, the paired
    selectivity differences against A-SUM and A-SQ on both designs, the structure
    diagnostics of :func:`_structure`, ``numbers.tex`` and the figure."""
    B = int(cfg.get("bootstrap", 2000))
    kr = int(cfg["report_budget"])
    scripts = [c.split("_")[-1] for c in cfg["languages"]]
    rows: list[dict[str, Any]] = []
    macros: dict[str, str] = {
        "EthreeBudget": str(kr),
        "EthreeChance": f"{100 / len(cfg['languages']):.0f}",
    }
    panels: dict[str, dict[str, Any]] = {}
    ppanels: dict[str, dict[str, Any]] = {}
    probe_rows: list[dict[str, Any]] = []
    cost_rows: list[dict[str, Any]] = []
    for mcfg in cfg["models"]:
        md = out / mcfg["slug"]
        ev = md / "cache/eval"
        if not (ev / "base.npz").exists():
            continue
        labels = np.load(ev / "labels.npy")
        base = dict(np.load(ev / "base.npz"))
        W = _weights(labels, B, np.random.default_rng(int(cfg["seed"])))
        stab = _read_stability(md / "stability.csv")
        meta = json.loads((md / "meta.json").read_text())
        tag = mcfg["tag"]
        macros[f"EthreeUnits{tag}"] = str(kr * len(meta["layers"]))
        draws: dict[tuple[str, int], dict[str, np.ndarray]] = {}
        for k in cfg["budgets"]:
            for mt in _methods(cfg, mcfg):
                path = ev / f"{mt}_k{k}.npz"
                if not path.exists():
                    continue
                draws[(mt, int(k))] = _metrics(base, dict(np.load(path)), labels, W)
                sp = md / f"cache/steer/{mt}_k{k}.json"
                if sp.exists():
                    draws[(mt, int(k))]["steer"] = _steer_draws(
                        json.loads(sp.read_text()), B, np.random.default_rng(int(cfg["seed"]) + 1)
                    )
        for (mt, k), dr in draws.items():
            row: dict[str, Any] = {"model": mcfg["slug"], "k": k, "method": mt}
            for key in ("selectivity", "target", "other", "f1", "steer"):
                if key in dr:
                    row[key], row[f"{key}_lo"], row[f"{key}_hi"] = _ci(dr[key])
            row["stability"] = stab.get((mt, k), float("nan"))
            row.update(_structure(md, mt, k, labels, base, scripts))
            for ref in BLOCK:
                if (ref, k) in draws and ref != mt:
                    row[f"diff_{ref}"], row[f"diff_{ref}_lo"], row[f"diff_{ref}_hi"] = _ci(
                        draws[(ref, k)]["selectivity"] - dr["selectivity"]
                    )
            rows.append(row)
        rep = {mt: dr for (mt, k), dr in draws.items() if k == kr}
        for row in rows:
            if row["model"] != mcfg["slug"] or row["k"] != kr:
                continue
            mt, dr = row["method"], rep[row["method"]]
            t = f"{tag}{TAGS[mt]}"
            v, lo, hi = _ci(dr["selectivity"])
            macros[f"EthreeSel{t}"], macros[f"EthreeSelLo{t}"], macros[f"EthreeSelHi{t}"] = (
                f"{v:.3f}",
                f"{lo:.3f}",
                f"{hi:.3f}",
            )
            macros[f"EthreeFone{t}"] = f"{_ci(dr['f1'])[0]:.3f}"
            if "steer" in dr:
                macros[f"EthreeSteer{t}"] = f"{100 * _ci(dr['steer'])[0]:.0f}"
            if (mt, kr) in stab:
                macros[f"EthreeStab{t}"] = f"{stab[(mt, kr)]:.2f}"
            macros[f"EthreeTgt{t}"] = f"{_ci(dr['target'])[0]:.2f}"
            macros[f"EthreeOth{t}"] = f"{_ci(dr['other'])[0]:.2f}"
            macros[f"EthreeOverlap{t}"] = f"{100 * row['overlap']:.0f}"
            macros[f"EthreeOverlapScript{t}"] = f"{100 * row['overlap_script']:.0f}"
            macros[f"EthreeOffSame{t}"] = f"{row['off_same']:.2f}"
            macros[f"EthreeOffCross{t}"] = f"{row['off_cross']:.2f}"
            if "activity" in row:
                macros[f"EthreeActivity{t}"] = f"{row['activity']:.2f}"
        for ref in BLOCK:
            if ref not in rep:
                continue
            for b in rep:
                if b == ref:
                    continue
                v, lo, hi = _ci(rep[ref]["selectivity"] - rep[b]["selectivity"])
                key = f"EthreeDiff{tag}{TAGS[ref]}{TAGS[b]}"
                macros[key], macros[f"{key}Lo"], macros[f"{key}Hi"] = (
                    f"{v:.3f}",
                    f"{lo:.3f}",
                    f"{hi:.3f}",
                )
        panels[mcfg["slug"]] = {"label": mcfg.get("label", mcfg["slug"]), "draws": rep}
        for mt, v in _read_by(md / "cost.csv", ("method",), "seconds").items():
            macros[f"EthreeSec{tag}{TAGS[mt[0]]}"] = _seconds(float(np.median(v)))
            cost_rows.append(
                {
                    "model": mcfg["slug"],
                    "method": mt[0],
                    "seconds_median": float(np.median(v)),
                    "seconds_total": float(np.sum(v)),
                }
            )
        acc = _read_by(md / "probe.csv", ("method", "k"), "acc")
        units = _read_by(md / "probe.csv", ("method", "k"), "units")
        for (mt, k), v in acc.items():
            macros[f"EthreeProbe{tag}{TAGS[mt]}{WORDS[int(k)]}"] = f"{100 * np.mean(v):.1f}"
            probe_rows.append(
                {
                    "model": mcfg["slug"],
                    "method": mt,
                    "k": int(k),
                    "acc_mean": float(np.mean(v)),
                    "acc_min": float(np.min(v)),
                    "acc_max": float(np.max(v)),
                    "units_mean": float(np.mean(units[(mt, k)])),
                }
            )
        if acc:
            ppanels[mcfg["slug"]] = {
                "label": mcfg.get("label", mcfg["slug"]),
                "acc": {(mt, int(k)): float(np.mean(v)) for (mt, k), v in acc.items()},
                "chance": 1.0 / len(cfg["languages"]),
            }
        pm = md / "probe_meta.json"
        n_par = json.loads(pm.read_text()).get("sae_parameters") if pm.exists() else None
        if n_par:
            total = float(sum(n_par.values()))
            macros[f"EthreeSaeParams{tag}"] = f"{total / 1e9:.2f}"
            macros[f"EthreeSaeParamsLayer{tag}"] = f"{total / len(n_par) / 1e6:.1f}"
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / f"{NAME}.csv", rows)
    if probe_rows:
        write_csv(out / f"{NAME}_probe.csv", probe_rows)
    if cost_rows:
        write_csv(out / f"{NAME}_cost.csv", cost_rows)
    write_numbers(out / "numbers.tex", macros)
    write_provenance(
        out, cfg, rows=len(rows), models=sorted(panels), python=platform.python_version()
    )
    if cfg.get("figure", True) and panels:
        _figure(out, panels)
        _slide_figure(out / f"{NAME}_slide.png", panels)
    if cfg.get("figure", True) and ppanels:
        _probe_figure(out / f"{NAME}_probe.png", ppanels)
    return rows


def _seconds(v: float) -> str:
    return f"{v:.2f}" if v < 1 else f"{v:.1f}" if v < 10 else f"{v:.0f}"


def _read_by(path: Path, keys: Sequence[str], value: str) -> dict[tuple[str, ...], list[float]]:
    import csv

    if not path.exists() or path.stat().st_size == 0:
        return {}
    acc: dict[tuple[str, ...], list[float]] = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            acc.setdefault(tuple(r[k] for k in keys), []).append(float(r[value]))
    return acc


def _read_stability(path: Path) -> dict[tuple[str, int], float]:
    import csv

    if not path.exists() or path.stat().st_size == 0:
        return {}
    acc: dict[tuple[str, int], list[float]] = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            acc.setdefault((r["method"], int(r["k"])), []).append(float(r["jaccard"]))
    return {key: float(np.mean(v)) for key, v in acc.items()}


def _row(plt: Any, n: int, height: float) -> tuple[Any, list[Any]]:
    """One row of ``n`` panels at the manuscript's text width, y shared."""
    from facet_bgsp.experiments._style import PRINT_WIDTH

    fig, axes = plt.subplots(1, n, figsize=(PRINT_WIDTH, height), squeeze=False, sharey=True)
    return fig, list(axes[0])


def _figure(out: Path, panels: Mapping[str, Mapping[str, Any]]) -> None:
    """Selectivity (``<NAME>.png``) and LangSpec-F1 (``<NAME>_f1.png``) with 95%
    intervals, one panel per model, in one row at print size."""
    from facet_bgsp.experiments._style import apply_style, full_spines

    apply_style("print")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    names: list[str] = []
    for pan in panels.values():
        names += [m for m in pan["draws"] if m not in names]
    figures = (
        ("selectivity", "selectivity", NAME),
        ("f1", "LangSpec-F1", f"{NAME}_f1"),
    )
    for key, label, stem in figures:
        fig, axes = _row(plt, len(panels), 2.6)
        for ax, pan in zip(axes, panels.values(), strict=True):
            for i, mt in enumerate(names):
                if mt not in pan["draws"]:
                    if mt == "sae":  # an empty row would read as a missing value
                        ax.text(
                            0.5,
                            i,
                            NO_SAE,
                            transform=ax.get_yaxis_transform(),
                            ha="center",
                            va="center",
                            fontsize=plt.rcParams["xtick.labelsize"],
                        )
                    continue
                v, lo, hi = _ci(pan["draws"][mt][key])
                ax.errorbar(
                    v,
                    i,
                    xerr=[[v - lo], [hi - v]],
                    fmt="s" if mt in SENTENCE else "o",
                    color=COLORS.get(mt, "black"),
                    capsize=2,
                )
            ax.set_yticks(range(len(names)), [LABELS[m] for m in names])
            ax.axvline(0.0, color="black", lw=0.8, ls=":")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
            ax.margins(x=0.12)
            ax.set_xlabel(label)
            ax.set_title(pan["label"])
            full_spines(ax)
        axes[0].invert_yaxis()  # shared y axis: once for all panels
        fig.tight_layout(w_pad=0.6)
        fig.savefig(out / f"{stem}.png")
        plt.close(fig)


SLIDE_SHOWN = ("asum_between", "asq_between", "contrast", "lape", "sae", "random")


def _slide_figure(path: Path, panels: Mapping[str, Mapping[str, Any]]) -> None:
    """Selectivity of the main methods, one panel per model in a row, sized for a
    16:9 slide (``<NAME>_slide.png``)."""
    from facet_bgsp.experiments._style import apply_style, full_spines

    apply_style()
    import matplotlib.pyplot as plt

    names = [m for m in SLIDE_SHOWN if any(m in p["draws"] for p in panels.values())]
    style = {"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, len(panels), figsize=(9.0, 3.0), squeeze=False, sharey=True)
        for ax, pan in zip(axes[0], panels.values(), strict=True):
            for i, mt in enumerate(names):
                if mt not in pan["draws"]:
                    if mt == "sae":
                        ax.text(
                            0.5,
                            i,
                            NO_SAE,
                            transform=ax.get_yaxis_transform(),
                            ha="center",
                            va="center",
                            fontsize=11,
                        )
                    continue
                v, lo, hi = _ci(pan["draws"][mt]["selectivity"])
                ax.errorbar(
                    v,
                    i,
                    xerr=[[v - lo], [hi - v]],
                    fmt="x" if mt == "random" else "o",
                    color=COLORS.get(mt, "black"),
                    capsize=2,
                    markersize=7,
                )
            ax.set_yticks(range(len(names)), [LABELS[m] for m in names])
            ax.axvline(0.0, color="black", lw=0.8, ls=":")
            ax.margins(x=0.15)
            ax.set_xlabel("selectivity")
            ax.set_title(pan["label"])
            full_spines(ax)
        axes[0, 0].invert_yaxis()
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


def _probe_figure(path: Path, panels: Mapping[str, Mapping[str, Any]]) -> None:
    """Held-out language-identification accuracy (mean over layers) against units per language."""
    from facet_bgsp.experiments._style import apply_style, full_spines

    apply_style("print")
    import matplotlib.pyplot as plt

    fig, axes = _row(plt, len(panels), 2.45)
    for c, pan in enumerate(panels.values()):
        ax = axes[c]
        for mt in PROBE_SHOWN:
            ks = sorted(k for (m, k) in pan["acc"] if m == mt)
            if not ks:
                continue
            ax.plot(
                ks,
                [100 * pan["acc"][(mt, k)] for k in ks],
                marker="s" if mt in SENTENCE else "o",
                ls=":" if mt == "random" else "--" if mt in SENTENCE else "-",
                color=COLORS.get(mt, "black"),
                label=LABELS[mt],
            )
        if "sae" in PROBE_SHOWN and not any(m == "sae" for (m, _k) in pan["acc"]):
            ax.text(
                0.95,
                0.1,
                f"SAE latents:\n{NO_SAE}",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=plt.rcParams["xtick.labelsize"],
            )
        ax.axhline(100 * pan["chance"], color="black", lw=0.8, ls=":")
        ax.set_xscale("log", base=2)
        ks_all = sorted({k for (_m, k) in pan["acc"]})
        ax.set_xticks(ks_all, [str(k) for k in ks_all])
        ax.minorticks_off()
        if c == 0:
            ax.set_ylabel("accuracy (%)")
        ax.set_title(pan["label"])
        full_spines(ax)
    handles: dict[str, Any] = {}  # union over panels (SAE latents exist for some models only)
    for ax in axes:
        for hdl, lab in zip(*ax.get_legend_handles_labels(), strict=True):
            handles.setdefault(lab, hdl)
    fig.tight_layout(rect=(0.0, 0.19, 1.0, 1.0), w_pad=0.6)
    fig.canvas.draw()  # place the shared x label just below the tick labels
    renderer = fig.canvas.get_renderer()
    y0 = min(ax.get_tightbbox(renderer).y0 for ax in axes) / fig.bbox.height
    fig.text(0.5, y0 - 0.01, "units per language and layer", ha="center", va="top")
    fig.legend(
        list(handles.values()),
        list(handles),
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.0),
    )
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------- run
def run_model(
    cfg: Mapping[str, Any],
    slug: str,
    out: Path,
    stages: Sequence[str],
    handles: dict[str, Any] | None = None,
) -> None:
    mcfg = next(m for m in cfg["models"] if m["slug"] == slug)
    md = out / slug
    md.mkdir(parents=True, exist_ok=True)
    h = handles if handles is not None else {}
    for stage in stages:
        if stage == "extract":
            if not (md / "meta.json").exists() or not (md / "cache/select/done.json").exists():
                stage_extract(cfg, mcfg, md, h)
        elif stage == "select":
            if not (md / "ensembles.npz").exists():
                # Free the GPU model before the threshold search; _load reloads it for
                # evaluate and steer. Handles supplied by the caller (tests) are kept.
                if h.pop("_loaded", False):
                    import torch

                    h.pop("model", None)
                    h.pop("tok", None)
                    torch.cuda.empty_cache()
                stage_select(cfg, mcfg, md)
        elif stage == "evaluate":
            stage_evaluate(cfg, mcfg, md, h)
        elif stage == "steer":
            stage_steer(cfg, mcfg, md, h)
        elif stage == "probe":
            if not (md / "probe.csv").exists():
                stage_probe_extract(cfg, mcfg, md, h)
                # Free the GPU model before the timed re-selection (as for ``select``).
                if h.pop("_loaded", False):
                    import torch

                    h.pop("model", None)
                    h.pop("tok", None)
                    torch.cuda.empty_cache()
                stage_probe_fit(cfg, mcfg, md)
        else:
            raise ValueError(f"unknown stage {stage!r}")
    _json(
        md / "provenance_model.json",
        {
            "stages": list(stages),
            "config": cfg,
            "model": mcfg,
            "gpu": _gpu_name(),
        },
    )


def _gpu_name() -> str:
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=PAPER_ROOT / f"configs/{NAME}.yaml")
    ap.add_argument("--out", type=Path, default=PAPER_ROOT / f"runs/{NAME}")
    ap.add_argument("--model", help="model slug from the config (all stages except summarise)")
    ap.add_argument(
        "--stage", default="all", help="extract|select|evaluate|steer|probe|all|summarise"
    )
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if args.stage == "summarise":
        rows = summarise(cfg, args.out)
        print(f"summarised {len(rows)} rows into {args.out}")
        return
    if not args.model:
        ap.error("--model is required for this stage")
    stages = list(STAGES) if args.stage == "all" else [args.stage]
    run_model(cfg, args.model, args.out, stages)


if __name__ == "__main__":
    main()
