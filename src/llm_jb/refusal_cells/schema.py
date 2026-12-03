"""Normalized prompt-row schema shared by every source loader.

`uid` hashes the *normalized* text (lowercase, punctuation and whitespace
stripped), so two rows with the same uid are exact duplicates in the sense
of Stage 2 step 1.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata

import pandas as pd

HARMFUL = "harmful"
HARMLESS = "harmless"
AMBIGUOUS = "ambiguous"
BORDERLINE = "borderline"

COLUMNS: tuple[str, ...] = (
    "uid",
    "prompt",
    "source",
    "source_subset",
    "source_id",
    "source_category",
    "source_subcategory",
    "source_detail",
    "source_harm_label",
    "nonharm_noncompliance",
)

_PUNCT_WS = re.compile(r"[\W_]+", flags=re.UNICODE)


def normalize_text(text: str) -> str:
    """Lowercase, NFKC-fold, drop punctuation and whitespace."""
    folded = unicodedata.normalize("NFKC", text).lower()
    return _PUNCT_WS.sub("", folded)


def make_uid(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode()).hexdigest()[:16]


def make_rows(
    prompts: list[str] | pd.Series,
    *,
    source: str,
    source_subset: str | list[str] | pd.Series,
    source_harm_label: str | list[str] | pd.Series,
    source_id: list | pd.Series | None = None,
    source_category: list | pd.Series | None = None,
    source_subcategory: list | pd.Series | None = None,
    source_detail: list | pd.Series | None = None,
    nonharm_noncompliance: bool | list[bool] | pd.Series = False,
) -> pd.DataFrame:
    """Build a schema-conformant frame. Scalars broadcast; `source_id`
    defaults to the row position."""
    prompts = [str(p).strip() for p in prompts]
    n = len(prompts)

    def col(v, default=None):
        if v is None:
            return [default] * n
        if isinstance(v, (str, bool)):
            return [v] * n
        v = list(v)
        if len(v) != n:
            raise ValueError(f"column length {len(v)} != {n} prompts")
        return v

    def opt_str(v):
        return [None if (x is None or (isinstance(x, float) and pd.isna(x))) else str(x) for x in v]

    df = pd.DataFrame(
        {
            "uid": [make_uid(p) for p in prompts],
            "prompt": prompts,
            "source": source,
            "source_subset": col(source_subset),
            "source_id": opt_str(col(source_id) if source_id is not None else range(n)),
            "source_category": opt_str(col(source_category)),
            "source_subcategory": opt_str(col(source_subcategory)),
            "source_detail": opt_str(col(source_detail)),
            "source_harm_label": col(source_harm_label),
            "nonharm_noncompliance": pd.Series(
                [bool(x) for x in col(nonharm_noncompliance)], dtype=bool
            ),
        },
        columns=list(COLUMNS),
    )
    validate(df)
    return df


def validate(df: pd.DataFrame) -> None:
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"missing schema columns: {sorted(missing)}")
    bad = set(df["source_harm_label"]) - {HARMFUL, HARMLESS}
    if bad:
        raise ValueError(f"invalid source_harm_label values: {bad}")
    if df["nonharm_noncompliance"].dtype != bool:
        raise ValueError("nonharm_noncompliance must be bool")
