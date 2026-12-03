"""Source registry: name -> `Source`. A source is enabled when the
`SourcesConfig` field of the same name is true."""

from __future__ import annotations

from llm_jb.refusal_cells.config import SourcesConfig
from llm_jb.refusal_cells.sources import expansion, harmful, harmless, mixed
from llm_jb.refusal_cells.sources.base import Source, SourceUnavailable

REGISTRY: dict[str, Source] = {
    s.name: s for s in (*harmful.SOURCES, *mixed.SOURCES, *harmless.SOURCES, *expansion.SOURCES)
}


def enabled_sources(cfg: SourcesConfig) -> list[Source]:
    return [s for name, s in REGISTRY.items() if getattr(cfg, name)]


__all__ = ["REGISTRY", "Source", "SourceUnavailable", "enabled_sources"]
