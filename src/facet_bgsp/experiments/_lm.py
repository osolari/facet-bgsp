"""Language-model plumbing for E3: MLP-neuron statistics, scoring, interventions.

A *neuron* is an input coordinate of the MLP output projection (Gemma-2 and
Qwen3: ``mlp.down_proj``, whose input is ``act(gate) * up``; BLOOM:
``mlp.dense_4h_to_h``, whose input is ``gelu(dense_h_to_4h)``; XGLM: ``fc2``,
whose input is ``gelu(fc1)``). Statistics are taken over real tokens; BOS and any
special token the tokenizer adds around the text are excluded.

Everything here needs ``torch`` and ``transformers`` (the ``gpu`` extra).
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


# ------------------------------------------------------------------ architectures
@dataclass(frozen=True)
class Arch:
    layers: str  # dotted path of the decoder-layer ModuleList
    down: str  # path, inside a layer, of the MLP output projection
    gate: str | None  # module whose output sign marks an active neuron (None: down input)
    sae_hooks: tuple[str, ...] = ()  # candidate SAE hook points inside a layer ("": its output)


_SWIGLU = dict(layers="model.layers", down="mlp.down_proj", gate="mlp.gate_proj")
ARCHS: dict[str, Arch] = {
    "gemma2": Arch(**_SWIGLU, sae_hooks=("post_feedforward_layernorm", "mlp")),
    "gemma": Arch(**_SWIGLU),
    "llama": Arch(**_SWIGLU),
    "mistral": Arch(**_SWIGLU),
    "qwen2": Arch(**_SWIGLU),
    # Qwen-Scope SAEs read the residual stream after each decoder layer.
    "qwen3": Arch(**_SWIGLU, sae_hooks=("",)),
    "bloom": Arch(layers="transformer.h", down="mlp.dense_4h_to_h", gate=None),
    "xglm": Arch(layers="model.layers", down="fc2", gate=None),
}


def arch_for(model: nn.Module) -> Arch:
    kind = model.config.model_type
    if kind not in ARCHS:
        raise ValueError(f"no E3 adapter for model_type {kind!r}; add one to ARCHS")
    return ARCHS[kind]


def _get(root: nn.Module, dotted: str) -> Any:
    """``root.<dotted>``; the empty path is ``root`` itself."""
    obj: Any = root
    for part in filter(None, dotted.split(".")):
        obj = getattr(obj, part)
    return obj


def decoder_layers(model: nn.Module, arch: Arch) -> list[nn.Module]:
    return list(_get(model, arch.layers))


def neuron_count(model: nn.Module, arch: Arch) -> int:
    return int(_get(decoder_layers(model, arch)[0], arch.down).in_features)


def load_model(
    name: str, *, dtype: str = "bfloat16", device: str = "cuda", attn_implementation: str = "eager"
) -> tuple[nn.Module, Any]:
    import transformers
    from packaging.version import Version
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # ``torch_dtype`` was renamed ``dtype`` in transformers 4.56.
    key = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    model = AutoModelForCausalLM.from_pretrained(
        name, attn_implementation=attn_implementation, **{key: getattr(torch, dtype)}
    )
    model.to(device).eval()
    model.requires_grad_(False)
    return model, tok


# ------------------------------------------------------------------ tokenisation
def _encode(
    tok: Any, texts: Sequence[str], max_length: int, device: str
) -> dict[str, torch.Tensor]:
    tok.padding_side = "right"
    enc = tok(
        list(texts), return_tensors="pt", padding=True, truncation=True, max_length=max_length
    )
    return {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}


def _added_ids(tok: Any) -> frozenset[int]:
    """BOS and the special tokens the tokenizer adds around a text (XGLM prepends
    ``</s>``); cached on the tokenizer."""
    cached = getattr(tok, "_e3_added_ids", None)
    if cached is not None:
        return cached
    ids: set[int] = set()
    bos = getattr(tok, "bos_token_id", None)
    if bos is not None:
        ids.add(int(bos))
    try:
        full = [int(i) for i in tok(["a b"], add_special_tokens=True)["input_ids"][0]]
        raw = [int(i) for i in tok(["a b"], add_special_tokens=False)["input_ids"][0]]
    except TypeError:  # stand-in tokenizers without ``add_special_tokens``
        full, raw = [], []
    special = {int(i) for i in (getattr(tok, "all_special_ids", None) or ())}
    for start in range(len(full) - len(raw) + 1):
        if raw and full[start : start + len(raw)] == raw:
            ids |= {int(i) for i in (*full[:start], *full[start + len(raw) :]) if i in special}
            break
    out = frozenset(ids)
    with suppress(AttributeError):
        tok._e3_added_ids = out
    return out


def _token_mask(enc: Mapping[str, torch.Tensor], tok: Any) -> torch.Tensor:
    """Real tokens other than BOS and tokenizer-added specials, shape (B, T), float."""
    mask = enc["attention_mask"].clone()
    for i in _added_ids(tok):
        mask[enc["input_ids"] == i] = 0
    return mask.float()


def _target_mask(enc: Mapping[str, torch.Tensor], tok: Any) -> torch.Tensor:
    """Positions ``t`` whose next token is real and not BOS, shape (B, T-1)."""
    return _token_mask(enc, tok)[:, 1:]


def _batches(n: int, size: int) -> Iterator[tuple[int, int]]:
    for start in range(0, n, size):
        yield start, min(n, start + size)


# --------------------------------------------------------------------------- SAEs
@dataclass
class JumpReLUSAE:
    """Gemma Scope sparse autoencoder: ``f = pre * 1[pre > threshold]``, ``pre = h W_enc + b_enc``."""

    W_enc: torch.Tensor
    W_dec: torch.Tensor
    b_enc: torch.Tensor
    b_dec: torch.Tensor
    threshold: torch.Tensor
    source: str = ""

    tensors = ("W_enc", "W_dec", "b_enc", "b_dec", "threshold")

    @property
    def width(self) -> int:
        return int(self.W_enc.shape[1])

    @property
    def n_parameters(self) -> int:
        return int(sum(getattr(self, a).numel() for a in self.tensors))

    def encode(self, h: torch.Tensor) -> torch.Tensor:
        pre = h.float() @ self.W_enc + self.b_enc
        return pre * (pre > self.threshold)

    def latents(self, h: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """Activations of latents ``idx`` only (JumpReLU gates each latent separately)."""
        pre = h.float() @ self.W_enc[:, idx] + self.b_enc[idx]
        return pre * (pre > self.threshold[idx])

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        return f @ self.W_dec + self.b_dec


@dataclass
class TopKSAE:
    """Qwen-Scope sparse autoencoder: the ``k`` largest of ``pre = h W_enc + b_enc``
    are kept, the rest set to zero; ``W_enc`` is stored (d, width), ``W_dec`` (width, d)."""

    W_enc: torch.Tensor
    W_dec: torch.Tensor
    b_enc: torch.Tensor
    b_dec: torch.Tensor
    k: int
    source: str = ""
    tensors = ("W_enc", "W_dec", "b_enc", "b_dec")

    @property
    def width(self) -> int:
        return int(self.W_enc.shape[1])

    @property
    def n_parameters(self) -> int:
        return int(sum(getattr(self, a).numel() for a in self.tensors))

    def encode(self, h: torch.Tensor) -> torch.Tensor:
        pre = h.float() @ self.W_enc + self.b_enc
        top = pre.topk(min(self.k, pre.shape[-1]), dim=-1)
        return torch.zeros_like(pre).scatter_(-1, top.indices, top.values)

    def latents(self, h: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """Activations of latents ``idx`` (needs the full encoding: top-k is joint)."""
        return self.encode(h)[..., idx]

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        return f @ self.W_dec + self.b_dec


SAE = JumpReLUSAE | TopKSAE


def load_gemma_scope(
    layers: Sequence[int],
    *,
    repo: str = "google/gemma-scope-2b-pt-mlp",
    width: str = "16k",
    target_l0: float = 100.0,
    device: str = "cuda",
) -> dict[int, JumpReLUSAE]:
    """Gemma Scope MLP SAEs; per layer the release whose average L0 is closest to ``target_l0``."""
    from huggingface_hub import hf_hub_download, list_repo_files

    files = list_repo_files(repo)
    out: dict[int, JumpReLUSAE] = {}
    for layer in layers:
        prefix = f"layer_{layer}/width_{width}/average_l0_"
        cands = [f for f in files if f.startswith(prefix) and f.endswith("params.npz")]
        if not cands:
            raise FileNotFoundError(f"no Gemma Scope SAE under {repo}/{prefix}*")
        best = min(cands, key=lambda f: abs(float(f[len(prefix) :].split("/")[0]) - target_l0))
        params = np.load(hf_hub_download(repo, best))
        t = {k: torch.tensor(params[k], dtype=torch.float32, device=device) for k in params.files}
        out[layer] = JumpReLUSAE(
            t["W_enc"], t["W_dec"], t["b_enc"], t["b_dec"], t["threshold"], source=f"{repo}/{best}"
        )
    return out


def load_qwen_scope(
    layers: Sequence[int],
    *,
    repo: str = "Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_100",
    k: int = 100,
    device: str = "cuda",
) -> dict[int, TopKSAE]:
    """Qwen-Scope residual-stream SAEs, one ``layer{n}.sae.pt`` per decoder layer."""
    from huggingface_hub import hf_hub_download

    out: dict[int, TopKSAE] = {}
    for layer in layers:
        name = f"layer{layer}.sae.pt"
        t = torch.load(hf_hub_download(repo, name), map_location="cpu", weights_only=True)
        d = int(t["b_dec"].numel())
        w_enc = t["W_enc"].float()
        w_dec = t["W_dec"].float()
        w_enc = w_enc if w_enc.shape[0] == d else w_enc.T  # -> (d, width)
        w_dec = w_dec if w_dec.shape[1] == d else w_dec.T  # -> (width, d)
        if w_enc.shape[0] != d or w_dec.shape[1] != d or w_enc.shape[1] != w_dec.shape[0]:
            raise ValueError(f"unexpected Qwen-Scope shapes in {repo}/{name}")
        out[layer] = TopKSAE(
            w_enc.contiguous().to(device),
            w_dec.contiguous().to(device),
            t["b_enc"].float().to(device),
            t["b_dec"].float().to(device),
            k=k,
            source=f"{repo}/{name}",
        )
    return out


@torch.no_grad()
def sae_explained_variance(
    model: nn.Module,
    tok: Any,
    arch: Arch,
    saes: Mapping[int, SAE],
    texts: Sequence[str],
    *,
    max_length: int,
    device: str,
    batch_size: int = 8,
) -> dict[str, dict[int, float]]:
    """Fraction of variance explained by each SAE at every candidate hook point."""
    # Process probe texts in mini-batches to avoid OOM on large batch x seq x hidden.
    layers = decoder_layers(model, arch)
    tokens: dict[tuple[str, int], list[torch.Tensor]] = {}
    for a, b in _batches(len(texts), batch_size):
        seen: dict[tuple[str, int], torch.Tensor] = {}
        handles = []
        for hook in arch.sae_hooks:
            for layer in saes:

                def fwd(
                    _m: Any,
                    _a: Any,
                    out: Any,
                    hook: str = hook,
                    layer: int = layer,
                    seen: dict = seen,
                ) -> None:
                    seen[(hook, layer)] = (out[0] if isinstance(out, tuple) else out).detach()

                handles.append(_get(layers[layer], hook).register_forward_hook(fwd))
        try:
            enc = _encode(tok, list(texts)[a:b], max_length, device)
            model(**enc)
        finally:
            for h in handles:
                h.remove()
        mask = _token_mask(enc, tok).bool()
        for key, h in seen.items():
            tokens.setdefault(key, []).append(h[mask].cpu())
    result: dict[str, dict[int, float]] = {hook: {} for hook in arch.sae_hooks}
    for (hook, layer), chunks in tokens.items():
        x = torch.cat(chunks).float().to(saes[layer].W_enc.device)
        rec = saes[layer].decode(saes[layer].encode(x))
        den = float(((x - x.mean(0)) ** 2).sum())
        result[hook][layer] = 1.0 - float(((x - rec) ** 2).sum()) / max(den, 1e-30)
    return result


# --------------------------------------------------------------------- statistics
def extract_statistics(
    model: nn.Module,
    tok: Any,
    arch: Arch,
    texts: Sequence[str],
    layers: Sequence[int],
    out: Path,
    *,
    batch_size: int,
    max_length: int,
    relevance: bool,
    device: str,
    saes: Mapping[int, SAE] | None = None,
    sae_hook: str | None = None,
) -> None:
    """Write per-sentence neuron statistics for ``layers`` to ``out`` (resumable).

    Files (``p`` sentences, ``n`` neurons): ``act_L{l}.npy`` (p, n) float16, the
    mean activation over the sentence's tokens; ``pos_L{l}.npy`` (p, n) uint8,
    the number of tokens on which the neuron is active (gate > 0); with
    ``relevance``, ``rel_L{l}.npy`` (p, n) float32, the gradient-times-activation
    relevance ``sum_t a_t * d log p(sentence) / d a_t``; with ``saes``,
    ``sae_L{l}.npy`` (p, width) float16, the mean SAE latent activation; and
    ``ntok.npy`` (p,) int32, the token counts.
    """
    out.mkdir(parents=True, exist_ok=True)
    if (out / "done.json").exists():
        return
    if max_length > 255:
        raise ValueError("max_length must be at most 255 (token counts are stored as uint8)")
    p, n = len(texts), neuron_count(model, arch)
    blocks = decoder_layers(model, arch)
    saes = dict(saes or {})

    def mm(name: str, dtype: Any, width: int) -> np.memmap:
        return np.lib.format.open_memmap(out / name, mode="w+", dtype=dtype, shape=(p, width))

    act = {ly: mm(f"act_L{ly}.npy", np.float16, n) for ly in layers}
    pos = {ly: mm(f"pos_L{ly}.npy", np.uint8, n) for ly in layers}
    rel = {ly: mm(f"rel_L{ly}.npy", np.float32, n) for ly in layers} if relevance else {}
    sae = {ly: mm(f"sae_L{ly}.npy", np.float16, saes[ly].width) for ly in saes}
    ntok = np.zeros(p, dtype=np.int32)

    state: dict[str, Any] = {}
    handles = []
    for ly in layers:

        def pre(_m: Any, args: tuple, ly: int = ly) -> None:
            x = args[0]
            msk = state["mask"][..., None]
            state["act"][ly] = (x.detach().float() * msk).sum(1)
            if arch.gate is None:
                state["pos"][ly] = ((x.detach() > 0).float() * msk).sum(1)
            if relevance:
                x.retain_grad()
                state["x"][ly] = x

        handles.append(_get(blocks[ly], arch.down).register_forward_pre_hook(pre))
        if arch.gate is not None:

            def gate(_m: Any, _a: Any, y: torch.Tensor, ly: int = ly) -> None:
                state["pos"][ly] = ((y.detach() > 0).float() * state["mask"][..., None]).sum(1)

            handles.append(_get(blocks[ly], arch.gate).register_forward_hook(gate))
    for ly, s in saes.items():
        if sae_hook is None:
            raise ValueError("saes given without sae_hook")

        def fwd(_m: Any, _a: Any, y: Any, ly: int = ly, s: SAE = s) -> None:
            h = (y[0] if isinstance(y, tuple) else y).detach()
            sae_dev = s.W_enc.device
            h_s = h.to(sae_dev).float()
            mask_s = state["mask"].to(sae_dev)
            state["sae"][ly] = (s.encode(h_s) * mask_s[..., None]).sum(1)

        handles.append(_get(blocks[ly], sae_hook).register_forward_hook(fwd))
    if relevance:
        emb = model.get_input_embeddings()
        handles.append(emb.register_forward_hook(lambda _m, _a, y: y.detach().requires_grad_(True)))

    try:
        for a, b in _batches(p, batch_size):
            enc = _encode(tok, texts[a:b], max_length, device)
            mask = _token_mask(enc, tok)
            state.update(mask=mask, act={}, pos={}, x={}, sae={})
            if relevance:
                with torch.enable_grad():
                    logits = model(**enc).logits[:, :-1].float()
                    lp = torch.log_softmax(logits, -1)
                    lp = lp.gather(-1, enc["input_ids"][:, 1:, None]).squeeze(-1)
                    (lp * _target_mask(enc, tok)).sum().backward()
                    del logits, lp
            else:
                with torch.no_grad():
                    model(**enc)
            missing = [ly for ly in layers if ly not in state["act"] or ly not in state["pos"]]
            if missing:
                raise RuntimeError(f"hooks did not fire on layers {missing}; check the adapter")
            cnt = mask.sum(1).clamp_min(1.0)
            ntok[a:b] = mask.sum(1).cpu().numpy().astype(np.int32)
            for ly in layers:
                act[ly][a:b] = (state["act"][ly] / cnt[:, None]).cpu().numpy().astype(np.float16)
                pos[ly][a:b] = state["pos"][ly].round().clamp(0, 255).cpu().numpy().astype(np.uint8)
                if relevance:
                    x = state["x"][ly]
                    if x.grad is None:
                        raise RuntimeError(f"no gradient reached layer {ly}")
                    r = (x.detach().float() * x.grad.float() * mask[..., None]).sum(1)
                    rel[ly][a:b] = r.cpu().numpy()
            for ly in saes:
                cnt_s = cnt.to(state["sae"][ly].device)
                sae[ly][a:b] = (
                    (state["sae"][ly].float() / cnt_s[:, None]).cpu().numpy().astype(np.float16)
                )
            state.clear()
    finally:
        for h in handles:
            h.remove()
    np.save(out / "ntok.npy", ntok)
    for arr in (*act.values(), *pos.values(), *rel.values(), *sae.values()):
        arr.flush()
    (out / "done.json").write_text(json.dumps({"p": p, "n": n, "layers": list(layers)}))


# ------------------------------------------------------------------ interventions
@contextmanager
def neuron_patch(
    model: nn.Module, arch: Arch, plan: Mapping[int, tuple[torch.Tensor, torch.Tensor | None]]
) -> Iterator[None]:
    """Set neuron activations: ``plan[layer] = (indices, values)``; ``values=None`` zeroes them."""
    blocks = decoder_layers(model, arch)
    handles = []
    for ly, (idx, vals) in plan.items():
        if idx.numel() == 0:
            continue

        def pre(_m: Any, args: tuple, idx: torch.Tensor = idx, vals: Any = vals) -> tuple:
            x = args[0].clone()
            x[..., idx] = 0 if vals is None else vals.to(x.dtype)
            return (x, *args[1:])

        handles.append(_get(blocks[ly], arch.down).register_forward_pre_hook(pre))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@contextmanager
def sae_patch(
    model: nn.Module,
    arch: Arch,
    saes: Mapping[int, SAE],
    hook: str,
    plan: Mapping[int, tuple[torch.Tensor, torch.Tensor | None]],
) -> Iterator[None]:
    """Replace selected SAE latents at ``hook``: removed (``None``) or clamped to values.

    The SAE error term is kept: ``h' = h + (v - f_E(h)) W_dec[E]``.
    """
    blocks = decoder_layers(model, arch)
    handles = []
    for ly, (idx, vals) in plan.items():
        if idx.numel() == 0:
            continue
        s = saes[ly]
        w_dec = s.W_dec[idx]

        def fwd(_m: Any, _a: Any, y: Any, s=s, idx=idx, w_dec=w_dec, vals=vals) -> Any:
            h = y[0] if isinstance(y, tuple) else y
            f = s.latents(h, idx)
            target = torch.zeros_like(f) if vals is None else vals.expand_as(f)
            new = (h.float() + (target - f) @ w_dec).to(h.dtype)
            return (new, *y[1:]) if isinstance(y, tuple) else new

        handles.append(_get(blocks[ly], hook).register_forward_hook(fwd))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


# ------------------------------------------------------------------------ scoring
@torch.no_grad()
def sentence_scores(
    model: nn.Module,
    tok: Any,
    texts: Sequence[str],
    *,
    batch_size: int,
    max_length: int,
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per sentence: mean next-token NLL, top-1 next-token accuracy, number of targets."""
    nll, acc, cnt = np.zeros(len(texts)), np.zeros(len(texts)), np.zeros(len(texts))
    for a, b in _batches(len(texts), batch_size):
        enc = _encode(tok, texts[a:b], max_length, device)
        logits = model(**enc).logits[:, :-1].float()
        tgt = enc["input_ids"][:, 1:]
        m = _target_mask(enc, tok)
        lp = torch.log_softmax(logits, -1).gather(-1, tgt[..., None]).squeeze(-1)
        hit = (logits.argmax(-1) == tgt).float()
        k = m.sum(1).clamp_min(1.0)
        nll[a:b] = (-(lp * m).sum(1) / k).cpu().numpy()
        acc[a:b] = ((hit * m).sum(1) / k).cpu().numpy()
        cnt[a:b] = m.sum(1).cpu().numpy()
        del logits, lp
    return nll, acc, cnt


@torch.no_grad()
def generate(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    *,
    max_new_tokens: int,
    batch_size: int,
    device: str,
) -> list[str]:
    """Greedy continuations (new text only)."""
    old = tok.padding_side
    tok.padding_side = "left"
    outs: list[str] = []
    try:
        for a, b in _batches(len(prompts), batch_size):
            enc = tok(list(prompts[a:b]), return_tensors="pt", padding=True)
            enc = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
            new = gen[:, enc["input_ids"].shape[1] :]
            outs.extend(tok.batch_decode(new, skip_special_tokens=True))
    finally:
        tok.padding_side = old
    return outs
