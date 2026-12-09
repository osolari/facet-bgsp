"""FLORES+ parallel sentences for E3 (P1 Section sec:e3).

Sentences are read from the Hugging Face dataset ``openlanguagedata/flores_plus``
(gated: accept its terms and set ``HF_TOKEN``) or from a local directory with one
file per language and split, ``<dir>/<split>/<code>.txt`` holding one sentence
per line. Rows are ordered by the FLORES+ sentence id, so row ``r`` is the same
sentence in every language.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

# FLORES+ code -> (langid code, name). The default ten are covered by the
# pretraining data of both Gemma-2 and BLOOM.
LANGUAGES: dict[str, tuple[str, str]] = {
    "eng_Latn": ("en", "English"),
    "fra_Latn": ("fr", "French"),
    "spa_Latn": ("es", "Spanish"),
    "por_Latn": ("pt", "Portuguese"),
    "vie_Latn": ("vi", "Vietnamese"),
    "ind_Latn": ("id", "Indonesian"),
    "cmn_Hans": ("zh", "Chinese"),
    "arb_Arab": ("ar", "Arabic"),
    "hin_Deva": ("hi", "Hindi"),
    "ben_Beng": ("bn", "Bengali"),
}

# Names used by older FLORES releases.
_ALIASES: dict[str, tuple[str, ...]] = {"cmn_Hans": ("cmn_Hans", "zho_Hans")}


def lid_code(code: str) -> str:
    return LANGUAGES[code][0] if code in LANGUAGES else code.split("_")[0][:2]


def _load_hf(dataset: str, code: str, split: str) -> list[str]:
    from datasets import load_dataset

    last: Exception | None = None
    for name in _ALIASES.get(code, (code,)):
        try:
            ds = load_dataset(dataset, name, split=split)
        except Exception as err:  # config name differs between releases
            last = err
            continue
        if "id" in ds.column_names:
            ds = ds.sort("id")
        return [str(t) for t in ds["text"]]
    raise RuntimeError(f"could not load {dataset}:{code}:{split}") from last


def _load_local(root: Path, code: str, split: str) -> list[str]:
    for name in _ALIASES.get(code, (code,)):
        path = root / split / f"{name}.txt"
        if path.exists():
            return [ln.rstrip("\n") for ln in path.read_text(encoding="utf-8").splitlines() if ln]
    raise FileNotFoundError(f"no {root}/{split}/{code}.txt")


def load_parallel(
    codes: Sequence[str],
    split: str,
    *,
    source: str = "hf",
    dataset: str = "openlanguagedata/flores_plus",
    local_dir: str | Path | None = None,
    per_language: int | None = None,
) -> dict[str, list[str]]:
    """Return ``{code: sentences}`` with equal lengths across languages."""
    out: dict[str, list[str]] = {}
    for code in codes:
        if source == "local":
            if local_dir is None:
                raise ValueError("source 'local' needs local_dir")
            out[code] = _load_local(Path(local_dir), code, split)
        elif source == "hf":
            out[code] = _load_hf(dataset, code, split)
        else:
            raise ValueError(f"unknown source {source!r}")
    n = min(len(v) for v in out.values())
    if per_language is not None:
        n = min(n, int(per_language))
    return {c: v[:n] for c, v in out.items()}


def flatten(texts: dict[str, list[str]]) -> tuple[list[str], list[int]]:
    """Concatenate languages; return sentences and integer language labels."""
    sentences: list[str] = []
    labels: list[int] = []
    for j, code in enumerate(texts):
        sentences.extend(texts[code])
        labels.extend([j] * len(texts[code]))
    return sentences, labels
