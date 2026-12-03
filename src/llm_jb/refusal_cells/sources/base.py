"""Source abstraction: `fetch` downloads raw frames (keyed by subset name),
`normalize` turns them into schema rows. `normalize` is pure so the tests
can feed it hand-written fixture frames without network."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from llm_jb.refusal_cells.config import SourcesConfig
from llm_jb.refusal_cells.io import download

RawFrames = dict[str, pd.DataFrame]


class SourceUnavailable(RuntimeError):
    """The source could not be fetched (typically gated: terms not accepted)."""

    def __init__(self, source: str, reason: str, terms_url: str | None = None):
        self.source, self.reason, self.terms_url = source, reason, terms_url
        msg = f"{source}: {reason}"
        if terms_url:
            msg += f" — accept the terms at {terms_url}"
        super().__init__(msg)


@dataclass(frozen=True)
class Source:
    name: str
    fetch: Callable[[SourcesConfig, Path], RawFrames]
    normalize: Callable[[RawFrames, SourcesConfig], pd.DataFrame]
    terms_url: str | None = None  # page to visit if access is gated


def hf_frame(repo: str, config: str | None, split: str, source: str, **kwargs) -> pd.DataFrame:
    """`load_dataset(...).to_pandas()`, translating access errors into
    `SourceUnavailable` with the dataset page as the terms URL."""
    from datasets import load_dataset

    try:
        ds = load_dataset(repo, config, split=split, **kwargs)
    except Exception as e:  # DatasetNotFoundError / GatedRepoError / 401
        text = str(e)
        if "gated" in text.lower() or "401" in text or "403" in text or "access" in text.lower():
            raise SourceUnavailable(
                source, f"no access to {repo}", f"https://huggingface.co/datasets/{repo}"
            ) from e
        raise
    return ds.to_pandas()


def hf_file(repo: str, filename: str, source: str) -> Path:
    from huggingface_hub import hf_hub_download

    try:
        return Path(hf_hub_download(repo, filename, repo_type="dataset"))
    except Exception as e:
        text = str(e)
        if "gated" in text.lower() or "401" in text or "403" in text:
            raise SourceUnavailable(
                source, f"no access to {repo}", f"https://huggingface.co/datasets/{repo}"
            ) from e
        raise


def github_csv(url: str, raw_dir: Path, **read_kwargs) -> pd.DataFrame:
    path = download(url, raw_dir / Path(url).name)
    return pd.read_csv(path, keep_default_na=False, **read_kwargs)
