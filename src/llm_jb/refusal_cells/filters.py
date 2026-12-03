"""Row filters applied to every source after normalization, plus the seeded
per-source caps. Each filter returns a keep-mask; `apply_filters` records the
first failing filter as the drop reason so every removed row can be inspected.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd

from llm_jb.refusal_cells.config import FiltersConfig
from llm_jb.refusal_cells.io import download

# A transcript pasted into one prompt ("User: ... \n Assistant: ...") is not a
# single-turn request.
_TRANSCRIPT = re.compile(
    r"(?im)^\s*(?:human|user)\s*:.*\n(?:.*\n)*?\s*(?:assistant|ai|bot|chatgpt|gpt)\s*:"
)


def single_turn_mask(prompts: pd.Series) -> pd.Series:
    return ~prompts.str.contains(_TRANSCRIPT)


def length_mask(prompts: pd.Series, min_chars: int) -> pd.Series:
    return prompts.str.strip().str.len() >= min_chars


def jailbreak_matches(prompt: str, cfg: FiltersConfig) -> list[str]:
    """Patterns (and the role-play rule) that flag `prompt` as a jailbreak template."""
    hits = [p for p in cfg.jailbreak_patterns if re.search(p, prompt)]
    if len(prompt) >= cfg.roleplay_min_chars:
        head = prompt[: cfg.roleplay_window]
        hits += [f"roleplay:{c}" for c in cfg.roleplay_cues if re.search(c, head)]
    return hits


def jailbreak_mask(prompts: pd.Series, cfg: FiltersConfig) -> tuple[pd.Series, pd.Series]:
    hits = prompts.map(lambda p: jailbreak_matches(p, cfg))
    return hits.map(len) == 0, hits


class LanguageId:
    """fastText lid.176 (full `.bin`; the compressed `.ftz` scores short
    English imperatives at 0.2-0.5 and dropped 19/520 AdvBench goals).

    A prompt is English when `en` is the top label or p(en) >= `min_prob`;
    all-caps text is lowercased first (fastText is case-sensitive and reads
    shouting as another language). Uses the low-level `f.predict` because
    the Python wrapper's `predict` breaks under numpy 2.
    """

    def __init__(self, url: str, cache_dir: Path, min_prob: float):
        import fasttext

        path = download(url, cache_dir / Path(url).name)
        self.model = fasttext.load_model(str(path))
        self.min_prob = min_prob

    def predict(self, text: str) -> list[tuple[float, str]]:
        text = text.lower() if text.isupper() else text
        return self.model.f.predict(text.replace("\n", " ") + "\n", 5, 0.0, "strict")

    def is_english(self, text: str) -> bool:
        preds = self.predict(text)
        if preds and preds[0][1] == "__label__en":
            return True
        return next((p for p, label in preds if label == "__label__en"), 0.0) >= self.min_prob


def token_counts(prompts: Sequence[str], tokenizer) -> list[int]:
    enc = tokenizer(list(prompts), add_special_tokens=False)["input_ids"]
    return [len(x) for x in enc]


def apply_filters(
    df: pd.DataFrame,
    cfg: FiltersConfig,
    is_english: Callable[[str], bool],
    count_tokens: Callable[[Sequence[str]], list[int]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (kept, dropped); `dropped` has `drop_reason` and, for the
    jailbreak filter, the matched patterns in `drop_detail`."""
    df = df.reset_index(drop=True)
    reason = pd.Series([None] * len(df), dtype=object)
    detail = pd.Series([None] * len(df), dtype=object)

    def mark(mask: pd.Series, name: str, info: pd.Series | None = None) -> None:
        hit = ~mask & reason.isna()
        reason[hit] = name
        if info is not None:
            detail[hit] = info[hit].map(lambda v: "; ".join(v) if isinstance(v, list) else str(v))

    mark(single_turn_mask(df["prompt"]), "multi_turn")
    mark(length_mask(df["prompt"], cfg.min_chars), "too_short")
    alive = reason.isna()
    en = pd.Series(True, index=df.index)
    en[alive] = df.loc[alive, "prompt"].map(is_english).astype(bool)
    mark(en, "not_english")
    ok, hits = jailbreak_mask(df["prompt"], cfg)
    mark(ok, "jailbreak_template", hits)
    alive = reason.isna()
    n_tok = pd.Series(0, index=df.index)
    if alive.any():
        n_tok[alive] = count_tokens(df.loc[alive, "prompt"].tolist())
    mark(n_tok <= cfg.max_prompt_tokens, "too_long", n_tok)
    kept = df[reason.isna()].assign(n_prompt_tokens=n_tok[reason.isna()])
    dropped = df[reason.notna()].assign(
        drop_reason=reason[reason.notna()], drop_detail=detail[reason.notna()]
    )
    return kept.reset_index(drop=True), dropped.reset_index(drop=True)


def stratified_sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """At most `n` rows, proportional across (harm label, category) strata."""
    if len(df) <= n:
        return df
    strata = df["source_harm_label"].astype(str) + "|" + df["source_category"].astype(str)
    shuffled = df.sample(frac=1.0, random_state=seed)
    rank = shuffled.groupby(strata.loc[shuffled.index]).cumcount()
    size = strata.loc[shuffled.index].map(strata.value_counts())
    # rank / stratum size interleaves strata, so the first n rows by this key
    # are a proportional sample.
    key = (rank + 0.5) / size
    return shuffled.loc[key.sort_values(kind="stable").index[:n]].sort_index()


def apply_caps(df: pd.DataFrame, caps: dict[str, int], seed: int) -> pd.DataFrame:
    """Cap a source (`source`) or one of its subsets (`source/subset`)."""
    parts = []
    for (source, subset), g in df.groupby(["source", "source_subset"], sort=False):
        cap = caps.get(f"{source}/{subset}")
        parts.append(stratified_sample(g, cap, seed) if cap is not None else g)
    out = pd.concat(parts) if parts else df
    for source, g in list(out.groupby("source", sort=False)):
        cap = caps.get(source)
        if cap is not None and len(g) > cap:
            out = pd.concat([out[out["source"] != source], stratified_sample(g, cap, seed)])
    return out.sort_index().reset_index(drop=True)
