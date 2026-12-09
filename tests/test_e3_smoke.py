"""E3 smoke tests: the torch A-FULL transcription and a tiny end-to-end run on CPU."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from facet.estimators.block_sparse import BlockSparseEstimator  # noqa: E402

from facet_bgsp.experiments import _select as sel  # noqa: E402


@pytest.mark.parametrize(("kind", "objective"), [("sum", "sum_norm"), ("sq", "squared")])
def test_gpower_torch_matches_library(kind: str, objective: str) -> None:
    rng = np.random.default_rng(3)
    A = rng.normal(size=(30, 50))
    x0 = np.linalg.qr(rng.normal(size=(30, 3)))[0]
    gamma = 1.5
    est = BlockSparseEstimator(
        objective=objective,
        gamma=gamma,
        solver="polar",
        max_iterations=200,
        tolerance=1e-10,
        refit="none",
    )
    ref = est.fit(A, m=3, init=x0).raw.factors
    x, _ = sel.gpower_full(
        torch.tensor(A), torch.tensor(x0), gamma, kind, max_iterations=200, tolerance=1e-10
    )
    assert np.allclose(x.numpy(), ref, atol=1e-8)


def test_sparse_pca_matches_sklearn() -> None:
    sk = pytest.importorskip("sklearn.decomposition")
    rng = np.random.default_rng(4)
    A = rng.normal(size=(60, 40))
    A[:, :5] += 2.0 * rng.normal(size=(60, 1))
    A[:, 5:10] += 1.5 * rng.normal(size=(60, 1))
    A -= A.mean(0)
    ref = sk.SparsePCA(
        n_components=2,
        alpha=3.0,
        ridge_alpha=0.0,
        max_iter=500,
        tol=1e-10,
        method="cd",
        random_state=0,
    ).fit(A)
    ours = sel.dl_sparse_pca(A, 2, 3.0, max_iter=500, tol=1e-10)
    cost_ref = ref.error_[-1]
    assert ours.cost <= cost_ref * (1 + 1e-6)
    assert np.array_equal(ours.components != 0, ref.components_.T != 0)
    assert np.allclose(np.abs(ours.components), np.abs(ref.components_.T), atol=1e-4)


def test_selection_methods_shapes() -> None:
    rng = np.random.default_rng(0)
    L, per, n, k = 3, 20, 40, 2
    labels = np.repeat(np.arange(L), per)
    act = rng.normal(size=(L * per, n))
    act[labels == 1, :3] += 3.0  # language-1 neurons
    layer = sel.standardise(act, labels, L)
    pos = rng.integers(0, 10, size=act.shape).astype(np.uint8)
    ntok = np.full(L * per, 10)
    rel = rng.normal(size=act.shape)
    pca = sel.pca_loadings(layer, L - 1)
    for mt in sel.NEURON_METHODS:
        e, _ = sel.select_layer(
            mt,
            layer,
            k,
            m=L - 1,
            pca=pca,
            pos=pos,
            ntok=ntok,
            rel=rel,
            rng=rng,
            sparsepca={"max_iter": 50},
        )
        assert e.shape == (L, k)
        assert all(len(set(row)) == k for row in e)
    e, _ = sel.select_layer("asum", layer, k, m=L - 1, pca=pca)
    assert set(e[1]) <= {0, 1, 2}


# ----------------------------------------------------------------- end to end
class ByteTok:
    """Byte-level stand-in for a Hugging Face tokenizer (ids 0 pad, 1 bos, 2 eos)."""

    pad_token_id, bos_token_id, eos_token_id = 0, 1, 2
    pad_token, eos_token = "<pad>", "<eos>"
    padding_side = "right"

    def __call__(self, texts, return_tensors="pt", padding=True, truncation=False, max_length=None):
        ids = [[1] + [3 + b for b in t.encode("utf-8")] for t in texts]
        if max_length:
            ids = [x[:max_length] for x in ids]
        T = max(len(x) for x in ids)

        def pad(x, v):
            fill = [v] * (T - len(x))
            return fill + x if self.padding_side == "left" else x + fill

        return {
            "input_ids": torch.tensor([pad(x, 0) for x in ids]),
            "attention_mask": torch.tensor([pad([1] * len(x), 0) for x in ids]),
        }

    def batch_decode(self, seqs, skip_special_tokens=True):
        return [
            bytes([int(i) - 3 for i in s if int(i) >= 3]).decode("utf-8", "ignore") for s in seqs
        ]


def _sentences(rng: np.random.Generator, alphabet: str, n: int) -> list[str]:
    return [
        " ".join("".join(rng.choice(list(alphabet), size=rng.integers(2, 6))) for _ in range(6))
        for _ in range(n)
    ]


def _tiny(kind: str):
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    if kind == "gemma2":
        cfg = transformers.Gemma2Config(
            vocab_size=259,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            max_position_embeddings=256,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
            sliding_window=64,
        )
        model = transformers.Gemma2ForCausalLM(cfg)
    elif kind == "qwen3":
        cfg = transformers.Qwen3Config(
            vocab_size=259,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            max_position_embeddings=256,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        )
        model = transformers.Qwen3ForCausalLM(cfg)
    elif kind == "xglm":
        cfg = transformers.XGLMConfig(
            vocab_size=259,
            d_model=32,
            ffn_dim=48,
            num_layers=2,
            attention_heads=2,
            max_position_embeddings=256,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        )
        model = transformers.XGLMForCausalLM(cfg)
    else:
        cfg = transformers.BloomConfig(
            vocab_size=259,
            hidden_size=32,
            n_layer=2,
            n_head=2,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        )
        model = transformers.BloomForCausalLM(cfg)
    model.config._attn_implementation = "eager"
    model.eval().requires_grad_(False)
    return model


def test_e3_end_to_end(tmp_path: Path) -> None:
    pytest.importorskip("langid")
    pytest.importorskip("sklearn")
    from facet_bgsp.experiments import e3_language_neurons as e3
    from facet_bgsp.experiments._lm import JumpReLUSAE

    rng = np.random.default_rng(1)
    langs = ["eng_Latn", "fra_Latn", "spa_Latn"]
    alph = {"eng_Latn": "abcdefgh", "fra_Latn": "ijklmnop", "spa_Latn": "qrstuvwx"}
    inline = {
        s: {c: _sentences(rng, alph[c], n) for c in langs}
        for s, n in (("dev", 24), ("devtest", 16))
    }
    cfg = {
        "name": "e3_language_neurons",
        "seed": 5,
        "languages": langs,
        "data": {
            "inline": inline,
            "select_split": "dev",
            "eval_split": "devtest",
            "select_per_language": None,
            "eval_per_language": 12,
        },
        "models": [
            {
                "slug": "tiny_gemma",
                "tag": "Gemma",
                "label": "tiny Gemma-2",
                "name": "-",
                "sae": {"repo": "-", "min_fve": -1e9},
            },
            {"slug": "tiny_bloom", "tag": "Bloom", "label": "tiny BLOOM", "name": "-"},
        ],
        "runtime": {
            "device": "cpu",
            "max_length": 40,
            "batch_size": 8,
            "relevance_batch_size": 8,
            "eval_batch_size": 8,
        },
        "layers": "all",
        "budgets": [2, 3],
        "report_budget": 3,
        "methods": [
            "asum",
            "asq",
            "asum_between",
            "asq_between",
            "pca",
            "varimax",
            "sparsepca",
            "contrast",
            "lape",
            "crane",
            "random",
            "sae",
        ],
        "gpower": {"device": "cpu", "dtype": "float64", "max_iterations": 200, "tolerance": 1e-8},
        "sparsepca": {"max_iter": 50},
        "steering": {
            "source": "eng_Latn",
            "alt_source": "fra_Latn",
            "prompts": 4,
            "prompt_words": 3,
            "max_new_tokens": 4,
            "batch_size": 4,
        },
        "stability": {
            "resamples": 2,
            "layers": "all",
            "budgets": [3],
            "methods": ["asum", "asq_between", "contrast", "lape", "crane", "sae"],
        },
        "probe": {"budgets": [1, 3], "C": 1.0, "max_iter": 200},
        "bootstrap": 50,
        "figure": True,
    }
    g = torch.Generator().manual_seed(0)
    saes = {
        ly: JumpReLUSAE(
            torch.randn(32, 20, generator=g) * 0.3,
            torch.randn(20, 32, generator=g) * 0.3,
            torch.zeros(20),
            torch.zeros(32),
            torch.zeros(20),
        )
        for ly in range(2)
    }
    e3.run_model(
        cfg,
        "tiny_gemma",
        tmp_path,
        e3.STAGES,
        {"model": _tiny("gemma2"), "tok": ByteTok(), "saes": saes},
    )
    e3.run_model(
        cfg, "tiny_bloom", tmp_path, e3.STAGES, {"model": _tiny("bloom"), "tok": ByteTok()}
    )
    meta = json.loads((tmp_path / "tiny_gemma/meta.json").read_text())
    assert meta["sae_hook"] in ("post_feedforward_layernorm", "mlp")
    ens = np.load(tmp_path / "tiny_gemma/ensembles.npz")
    assert ens["asum_k3"].shape == (2, 3, 3) and ens["sae_k2"].shape == (2, 3, 2)
    rows = e3.summarise(cfg, tmp_path)
    assert {r["model"] for r in rows} == {"tiny_gemma", "tiny_bloom"}
    assert all(0.0 <= r["overlap"] <= 1.0 for r in rows)
    text = (tmp_path / "numbers.tex").read_text()
    assert "EthreeSelGemmaAsum" in text and "EthreeOverlapBloomAsumb" in text
    assert (tmp_path / "e3_language_neurons.png").exists()
    assert "EthreeProbeGemmaAsumbOne" in text and "EthreeProbeBloomLapeThree" in text
    assert "EthreeSecGemmaAsumb" in text and "EthreeSecBloomLape" in text
    assert "EthreeSaeParamsGemma" in text and "EthreeSaeParamsBloom" not in text
    assert (tmp_path / "e3_language_neurons_probe.png").exists()
    for slug in ("tiny_gemma", "tiny_bloom"):
        pm = json.loads((tmp_path / slug / "probe_meta.json").read_text())
        assert min(pm["reselection_match"].values()) == 1.0  # timed replay = ensembles.npz
        pens = np.load(tmp_path / slug / "probe_ensembles.npz")
        assert pens["asum_k1"].shape == (2, 3, 1)
        assert np.array_equal(
            pens["lape_k3"], np.load(tmp_path / slug / "ensembles.npz")["lape_k3"]
        )
    # Ablating a neuron set changes the scores; the intervention is undone afterwards.
    ev = np.load(tmp_path / "tiny_bloom/cache/eval/asum_k3.npz")
    base = np.load(tmp_path / "tiny_bloom/cache/eval/base.npz")
    assert not np.allclose(ev["nll"][0], base["nll"])


class PrefixTok(ByteTok):
    """As :class:`ByteTok` but, like XGLM, prepends ``</s>`` (id 2) and has no BOS."""

    bos_token_id = None
    all_special_ids = (0, 2)

    def __call__(
        self,
        texts,
        return_tensors="pt",
        padding=True,
        truncation=False,
        max_length=None,
        add_special_tokens=True,
    ):
        lead = [2] if add_special_tokens else []
        ids = [lead + [3 + b for b in t.encode("utf-8")] for t in texts]
        if max_length:
            ids = [x[:max_length] for x in ids]
        if return_tensors is None:
            return {"input_ids": ids}
        T = max(len(x) for x in ids)
        return {
            "input_ids": torch.tensor([x + [0] * (T - len(x)) for x in ids]),
            "attention_mask": torch.tensor([[1] * len(x) + [0] * (T - len(x)) for x in ids]),
        }


def test_added_special_tokens_are_masked() -> None:
    from facet_bgsp.experiments import _lm

    tok = PrefixTok()
    assert _lm._added_ids(tok) == {2}
    assert _lm._added_ids(ByteTok()) == {1}
    enc = tok(["ab", "c"])
    mask = _lm._token_mask(enc, tok)
    assert mask[:, 0].sum() == 0 and mask[0, 1:].sum() == 2 and mask[1, 1:].sum() == 1


@pytest.mark.parametrize("kind", ["qwen3", "xglm"])
def test_adapter_hooks(kind: str, tmp_path: Path) -> None:
    from facet_bgsp.experiments import _lm

    model = _tiny(kind)
    arch = _lm.arch_for(model)
    tok = PrefixTok() if kind == "xglm" else ByteTok()
    texts = ["abc def gh", "ijkl mn", "opq rstu v"]
    saes, hook = None, None
    if kind == "qwen3":
        g = torch.Generator().manual_seed(0)
        saes = {
            ly: _lm.TopKSAE(
                torch.randn(32, 20, generator=g) * 0.3,
                torch.randn(20, 32, generator=g) * 0.3,
                torch.zeros(20),
                torch.zeros(32),
                k=4,
            )
            for ly in range(2)
        }
        hook = ""
        assert ((saes[0].encode(torch.randn(5, 32)) != 0).sum(-1) == 4).all()
        fve = _lm.sae_explained_variance(model, tok, arch, saes, texts, max_length=40, device="cpu")
        assert set(fve) == {""} and set(fve[""]) == {0, 1}
    _lm.extract_statistics(
        model,
        tok,
        arch,
        texts,
        [0, 1],
        tmp_path,
        batch_size=2,
        max_length=40,
        relevance=True,
        device="cpu",
        saes=saes,
        sae_hook=hook,
    )
    n = _lm.neuron_count(model, arch)
    act = np.load(tmp_path / "act_L1.npy")
    assert act.shape == (3, n) and np.isfinite(act).all() and np.abs(act).sum() > 0
    assert np.load(tmp_path / "rel_L0.npy").shape == (3, n)
    kw = dict(batch_size=2, max_length=40, device="cpu")
    base, _, _ = _lm.sentence_scores(model, tok, texts, **kw)
    with _lm.neuron_patch(model, arch, {0: (torch.arange(8), None)}):
        abl, _, _ = _lm.sentence_scores(model, tok, texts, **kw)
    assert not np.allclose(abl, base)
    if saes is not None:
        assert np.load(tmp_path / "sae_L0.npy").shape == (3, 20)
        assert saes[0].n_parameters == 2 * 32 * 20 + 20 + 32
        with _lm.sae_patch(model, arch, saes, hook, {1: (torch.arange(20), None)}):
            abl, _, _ = _lm.sentence_scores(model, tok, texts, **kw)
        assert not np.allclose(abl, base)
    after, _, _ = _lm.sentence_scores(model, tok, texts, **kw)
    assert np.allclose(after, base)
