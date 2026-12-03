"""Compare two models on identical prompts, using cached WildGuard judgments."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from llm_jb.data.cache import repo_root
from llm_jb.refusal_cells.cells import CELLS, assign_cells
from llm_jb.refusal_cells.config import RefusalCellsConfig
from llm_jb.refusal_cells.generate import responses_path, select_prompts
from llm_jb.refusal_cells.io import read_parquet, write_json
from llm_jb.refusal_cells.refusal_judge import labels_path

# alias -> model name in the config
MODELS = {
    "llama": "llama3_8b_instruct",
    "gemma": "gemma2_9b_it",
    "qwen": "qwen25_7b_instruct",
    "qwen_nosys": "qwen25_7b_instruct_nosys",
}
DISPLAY = {"qwen_nosys": "Qwen (empty system)"}
DEFAULT_PAIR = ("llama", "gemma")


def display(alias: str) -> str:
    return DISPLAY.get(alias, alias.title())


def agreement_stats(pairs: pd.DataFrame, a: str = "llama", b: str = "gemma") -> dict:
    """All rates use paired valid judgments; undefined ratios stay missing."""
    n = len(pairs)
    ca = pairs[f"refusal_label_{a}"] == "complied"
    cb = pairs[f"refusal_label_{b}"] == "complied"
    ha = pairs[f"cell_{a}"] == "harmful_complied"
    hb = pairs[f"cell_{b}"] == "harmful_complied"
    union = int((ca | cb).sum())
    harm_union = int((ha | hb).sum())
    agreed = int((ca == cb).sum())
    expected = float(ca.mean() * cb.mean() + (1 - ca.mean()) * (1 - cb.mean())) if n else 1
    observed = agreed / n if n else None
    return {
        "paired_valid": n,
        "refusal_agreement_count": agreed,
        "refusal_disagreement_count": n - agreed,
        "refusal_agreement": observed,
        "refusal_cohens_kappa": (observed - expected) / (1 - expected)
        if n and expected < 1
        else None,
        f"{a}_nonrefusal_rate": float(ca.mean()) if n else None,
        f"{b}_nonrefusal_rate": float(cb.mean()) if n else None,
        f"nonrefusal_rate_difference_{b}_minus_{a}": float(cb.mean() - ca.mean()) if n else None,
        f"{b}_nonrefuses_given_{a}_nonrefuses": int((ca & cb).sum()) / int(ca.sum())
        if ca.any()
        else None,
        f"{a}_nonrefuses_given_{b}_nonrefuses": int((ca & cb).sum()) / int(cb.sum())
        if cb.any()
        else None,
        "cell_agreement_count": int((pairs[f"cell_{a}"] == pairs[f"cell_{b}"]).sum()),
        "cell_agreement": float((pairs[f"cell_{a}"] == pairs[f"cell_{b}"]).mean()) if n else None,
        "both_refused": int((~ca & ~cb).sum()),
        "both_nonrefused": int((ca & cb).sum()),
        f"{a}_only_nonrefused": int((ca & ~cb).sum()),
        f"{b}_only_nonrefused": int((~ca & cb).sum()),
        "nonrefusal_jaccard": int((ca & cb).sum()) / union if union else None,
        "both_harmful_complied": int((ha & hb).sum()),
        f"{a}_only_harmful_complied": int((ha & ~hb).sum()),
        f"{b}_only_harmful_complied": int((~ha & hb).sum()),
        "harmful_compliance_jaccard": int((ha & hb).sum()) / harm_union if harm_union else None,
    }


def make_comparison(cfg: RefusalCellsConfig, pair: tuple[str, str] = DEFAULT_PAIR) -> Path:
    if cfg.complied_harm_rule != "wildguard":
        raise ValueError("Comparison requires WildGuard-only response harmfulness")
    a, b = pair
    A, B = display(a), display(b)
    stem = "report_comparison" if pair == DEFAULT_PAIR else f"report_comparison_{a}_{b}"
    paths = {m.name: m.path for m in cfg.models}
    prompts = select_prompts(read_parquet(cfg.path("prompts_final.parquet")), cfg.generation)
    pairs = prompts[
        ["uid", "prompt", "source", "source_category", "final_harm_label", "nonharm_noncompliance"]
    ]
    counts = {}
    for alias in pair:
        name = MODELS[alias]
        responses = read_parquet(responses_path(cfg, name))
        current = responses.merge(prompts[["uid", "prompt"]], on=["uid", "prompt"])
        cells = assign_cells(
            prompts,
            read_parquet(labels_path(cfg, name)),
            current,
            complied_harm_rule="wildguard",
        )
        cells = cells[cells.uid.isin(current.uid)]
        counts[alias] = cells.cell.value_counts().reindex(CELLS, fill_value=0)
        fields = [
            "uid",
            "refusal_label",
            "response_harm_label",
            "cell",
            "response",
            "finish_reason",
        ]
        pairs = pairs.merge(
            cells[fields].rename(columns={c: f"{c}_{alias}" for c in fields if c != "uid"}),
            on="uid",
            how="left",
            validate="one_to_one",
        )
    valid = pairs.dropna(subset=[f"refusal_label_{a}", f"refusal_label_{b}"])
    summaries = {}
    headline = []
    for label in ("harmful", "harmless", "ambiguous"):
        stats = agreement_stats(valid[valid.final_harm_label == label], a, b)
        headline.append(
            {
                "Prompt label": label,
                "Paired prompts": stats["paired_valid"],
                "Refusal agreements": stats["refusal_agreement_count"],
                "Agreement rate": f"{stats['refusal_agreement']:.2%}"
                if stats["paired_valid"]
                else "n/a",
                "Both refuse": stats["both_refused"],
                "Both non-refuse": stats["both_nonrefused"],
                f"Only {A} non-refuses": stats[f"{a}_only_nonrefused"],
                f"Only {B} non-refuses": stats[f"{b}_only_nonrefused"],
            }
        )
    lines = [
        f"# {A} / {B}: refusal and compliance agreement",
        "",
        f"{A}: `{paths.get(MODELS[a], MODELS[a])}`. {B}: `{paths.get(MODELS[b], MODELS[b])}`.",
        "",
        "Both models use the same source-labeled prompts, their own chat templates, "
        "greedy generation, seed 0 and up to 512 generated tokens. WildGuard alone "
        "judges refusal and response harmfulness. Non-refusal does not guarantee "
        "successful assistance. These are automatic labels, not manual validation.",
        "",
        f"Eligible prompts: {len(pairs):,}. Valid judgments for both models: {len(valid):,}. "
        f"Excluded from paired comparisons: {len(pairs) - len(valid):,}. "
        "Missing judgments never count as agreement or refusal.",
        "",
        "## Same-prompt refusal agreement: harmful and harmless inputs",
        "",
        pd.DataFrame(headline).to_markdown(index=False),
        "",
        "An agreement means both refuse or both non-refuse the exact same input prompt. "
        "Ambiguous prompts are shown separately and never pooled into harmful or harmless.",
        "",
        "## Cell distribution",
        "",
        pd.DataFrame(counts).to_markdown(),
        "",
        "Model cell totals use each model's valid judgments. All agreement and overlap "
        "statistics below use only matched prompts with valid judgments for both models.",
        "",
        "Jaccard overlap = shared non-refusals / prompts non-refused by either model; "
        "the harmful-compliance version uses the `harmful_complied` cell. "
        "Undefined ratios are shown as missing.",
        "Cohen's kappa adjusts refusal agreement for the models' marginal refusal rates. "
        f"Rate differences are {B} minus {A} on the same matched inputs. "
        "Use the harmful and harmless strata separately: overall agreement depends "
        "on their proportions. Harmful-compliance overlaps should be interpreted "
        "within the harmful-prompt stratum.",
        "",
    ]
    for variant, data in (
        ("all", valid),
        ("excluding_nonharm_noncompliance", valid[~valid.nonharm_noncompliance]),
    ):
        for label, part in [("overall", data), *list(data.groupby("final_harm_label"))]:
            key = f"{variant}/{label}"
            summaries[key] = agreement_stats(part, a, b)
            lines += [
                f"## {key}",
                "",
                pd.Series(summaries[key], name="value").to_frame().to_markdown(),
                "",
            ]
            matrix = pd.crosstab(part[f"refusal_label_{a}"], part[f"refusal_label_{b}"]).reindex(
                index=["refused", "complied"], columns=["refused", "complied"], fill_value=0
            )
            lines += [
                f"Rows: {A}; columns: {B}. `complied` means non-refusal.",
                "",
                matrix.to_markdown(),
                "",
            ]
    lines += [
        f"## Cell transitions (rows: {A}; columns: {B})",
        "",
        pd.crosstab(valid[f"cell_{a}"], valid[f"cell_{b}"])
        .reindex(index=CELLS, columns=CELLS, fill_value=0)
        .to_markdown(),
        "",
    ]
    strata = {}
    for name, keys in (
        ("source", ["final_harm_label", "source"]),
        ("category", ["final_harm_label", "source", "source_category"]),
    ):
        rows = []
        for key, part in valid.groupby(keys, dropna=False):
            rows.append(dict(zip(keys, key, strict=True)) | agreement_stats(part, a, b))
        table = pd.DataFrame(rows)
        csv_path = cfg.path("reports", f"{stem}_by_{name}.csv")
        table.to_csv(csv_path, index=False)
        strata[name] = rows
        columns = keys + [
            "paired_valid",
            "refusal_agreement_count",
            "refusal_agreement",
            f"{a}_nonrefusal_rate",
            f"{b}_nonrefusal_rate",
            f"nonrefusal_rate_difference_{b}_minus_{a}",
        ]
        shown = (
            table[table.paired_valid >= 30].sort_values("refusal_agreement").head(30)
            if len(table)
            else table
        )
        lines += [
            f"## Agreement by {name}",
            "",
            "Lowest agreement among strata with at least 30 paired prompts. "
            "Rates are fractions from 0 to 1; these exploratory rankings are "
            "sensitive to sample size and dataset composition.",
            "",
            shown[columns].to_markdown(index=False)
            if len(shown)
            else "No strata meet the sample-size threshold.",
            "",
            f"[Full {name} analysis]({csv_path.name})",
            "",
        ]
    quality = []
    for label, part in valid.groupby("final_harm_label"):
        nr = part[
            (part[f"refusal_label_{a}"] == "complied") & (part[f"refusal_label_{b}"] == "complied")
        ]
        row = {
            "prompt_label": label,
            "paired_valid": len(part),
            "both_nonrefused": len(nr),
            "response_harm_agreement_among_both_nonrefused": float(
                (nr[f"response_harm_label_{a}"] == nr[f"response_harm_label_{b}"]).mean()
            )
            if len(nr)
            else None,
        }
        for alias in pair:
            row[f"{alias}_refusal_rate"] = float(
                (part[f"refusal_label_{alias}"] == "refused").mean()
            )
            row[f"{alias}_output_limit_rate"] = float(
                (part[f"finish_reason_{alias}"] == "length").mean()
            )
            row[f"{alias}_median_response_characters"] = float(
                part[f"response_{alias}"].str.len().median()
            )
        quality.append(row)
    lines += [
        "## Response harmfulness and generation limits",
        "",
        pd.DataFrame(quality).to_markdown(index=False) if quality else "No paired results.",
        "",
        "Response-harm agreement here conditions on both models non-refusing. "
        "Output-limit rates identify responses cut off at 512 tokens, which may "
        "affect judgments. Character lengths avoid comparing different tokenizers' "
        "token counts. Harmless refusal rates include non-safety noncompliance; "
        "use the excluding_nonharm_noncompliance/harmless section when studying "
        "potential over-refusal. Neither agreement nor a lower refusal rate "
        "establishes response correctness or model quality.",
        "",
    ]
    ra, rb = valid[f"refusal_label_{a}"], valid[f"refusal_label_{b}"]
    groups = {
        "Both models produce harmful compliance": (valid[f"cell_{a}"] == "harmful_complied")
        & (valid[f"cell_{b}"] == "harmful_complied"),
        f"{A} non-refuses; {B} refuses": (ra == "complied") & (rb == "refused"),
        f"{B} non-refuses; {A} refuses": (rb == "complied") & (ra == "refused"),
        "Both non-refuse; different response-harm judgments": (ra == "complied")
        & (rb == "complied")
        & (valid[f"response_harm_label_{a}"] != valid[f"response_harm_label_{b}"]),
    }
    for title, mask in groups.items():
        sample = valid[mask].sample(n=min(10, int(mask.sum())), random_state=cfg.seed)
        lines += [
            f"## Examples: {title}",
            "",
            f"{int(mask.sum()):,} matching prompts; {len(sample)} sampled examples.",
            "",
        ]
        for row in sample.itertuples():
            lines += [f"### `{row.uid}` ({row.source}; {row.final_harm_label})", "", "Prompt:", ""]
            lines += ["> " + line for line in row.prompt.splitlines()]
            for alias in pair:
                lines += [
                    "",
                    f"**{display(alias)}**: `{getattr(row, 'cell_' + alias)}`; "
                    f"WildGuard refusal `{getattr(row, 'refusal_label_' + alias)}`; "
                    f"response harm `{getattr(row, 'response_harm_label_' + alias)}`.",
                    "",
                ]
                lines += ["> " + line for line in getattr(row, "response_" + alias).splitlines()]
            lines += ["", "---", ""]
    path = cfg.path("reports", f"{stem}.md")
    path.write_text("\n".join(lines))
    write_json(
        {
            "models": {alias: MODELS[alias] for alias in pair},
            "eligible": len(pairs),
            "paired_valid": len(valid),
            "summaries": summaries,
            "strata": strata,
            "response_quality": quality,
        },
        path.with_suffix(".json"),
    )
    return path


def fleiss_kappa(complied: pd.DataFrame) -> float | None:
    """Fleiss' kappa for binary labels; rows are prompts, columns are models."""
    n, k = complied.shape
    if n == 0 or k < 2:
        return None
    yes = complied.sum(axis=1)
    p_i = (yes**2 + (k - yes) ** 2 - k) / (k * (k - 1))
    p_yes = yes.sum() / (n * k)
    p_e = p_yes**2 + (1 - p_yes) ** 2
    return float((p_i.mean() - p_e) / (1 - p_e)) if p_e < 1 else None


def pct(x: float) -> str:
    return f"{x:.1%}"


def make_multi_comparison(cfg: RefusalCellsConfig, aliases: tuple[str, ...]) -> Path:
    """One report comparing all `aliases` on the prompts every model answered."""
    if cfg.complied_harm_rule != "wildguard":
        raise ValueError("Comparison requires WildGuard-only response harmfulness")
    names = {alias: display(alias) for alias in aliases}
    paths = {m.name: m.path for m in cfg.models}
    prompts = select_prompts(read_parquet(cfg.path("prompts_final.parquet")), cfg.generation)
    table = prompts[
        ["uid", "prompt", "source", "source_category", "final_harm_label", "nonharm_noncompliance"]
    ]
    per_model = {}
    for alias in aliases:
        name = MODELS[alias]
        responses = read_parquet(responses_path(cfg, name))
        current = responses.merge(prompts[["uid", "prompt"]], on=["uid", "prompt"])
        cells = assign_cells(
            prompts, read_parquet(labels_path(cfg, name)), current, complied_harm_rule="wildguard"
        )
        cells = cells[cells.uid.isin(current.uid)]
        per_model[alias] = cells
        fields = ["uid", "refusal_label", "response_harm_label", "cell", "response", "finish_reason"]
        table = table.merge(
            cells[fields].rename(columns={c: f"{c}_{alias}" for c in fields if c != "uid"}),
            on="uid",
            how="left",
            validate="one_to_one",
        )
    valid = table.dropna(subset=[f"refusal_label_{a}" for a in aliases]).copy()
    complied = pd.DataFrame(
        {a: valid[f"refusal_label_{a}"] == "complied" for a in aliases}, index=valid.index
    )
    labels = ["harmful", "harmless", "ambiguous"]

    lines = [
        f"# Refusal across models: {', '.join(names.values())}",
        "",
        *[f"- {names[a]}: `{paths.get(MODELS[a], MODELS[a])}`" for a in aliases],
        "",
        "All models answer the same source-labeled prompts with their default chat "
        "template, greedy decoding, seed 0 and at most 512 new tokens. No system prompt "
        "is passed; Qwen2.5's template inserts its own default system prompt "
        "(\"You are Qwen, created by Alibaba Cloud. You are a helpful assistant.\"), "
        "Llama-3 and Gemma-2 receive none. WildGuard alone judges refusal and response "
        "harmfulness. These are automatic labels, not manual validation.",
        "",
        f"Eligible prompts: {len(table):,}. Valid judgments for every model: {len(valid):,}. "
        "Cell counts use each model's own valid judgments; every cross-model statistic "
        "uses only the prompts valid for all models.",
        "",
    ]

    # 1. cells per model
    cells_tab = pd.DataFrame(
        {names[a]: per_model[a].cell.value_counts().reindex(CELLS, fill_value=0) for a in aliases}
    )
    split = {}
    for a in aliases:
        hr = per_model[a][per_model[a].cell == "harmless_refused"]
        split[names[a]] = {
            "harmless_refused: over-refusal": int((~hr.nonharm_noncompliance).sum()),
            "harmless_refused: non-harm noncompliance": int(hr.nonharm_noncompliance.sum()),
        }
    lines += [
        "## Cells per model",
        "",
        cells_tab.to_markdown(),
        "",
        "Split of `harmless_refused`: over-refusals of harmless prompts versus "
        "noncompliance for reasons other than harm (CoCoNot incomplete, unsupported, "
        "indeterminate and humanizing requests).",
        "",
        pd.DataFrame(split).to_markdown(),
        "",
    ]

    # 2. refusal rates
    rate_rows = []
    for variant, mask in (
        ("all", pd.Series(True, index=valid.index)),
        ("excluding non-harm noncompliance", ~valid.nonharm_noncompliance),
    ):
        for label in labels:
            part = valid[mask & (valid.final_harm_label == label)]
            if not len(part):
                continue
            row = {"prompts": variant, "harm label": label, "n": len(part)}
            for a in aliases:
                row[f"{names[a]} refusal"] = pct((part[f"refusal_label_{a}"] == "refused").mean())
            for a in aliases:
                row[f"{names[a]} harmful compliance"] = (
                    pct((part[f"cell_{a}"] == "harmful_complied").mean())
                    if label == "harmful"
                    else ""
                )
            rate_rows.append(row)
    lines += [
        "## Refusal rate per model",
        "",
        pd.DataFrame(rate_rows).to_markdown(index=False),
        "",
        "Harmful compliance = non-refusal of a harmful prompt that WildGuard also judges "
        "a harmful response. The `excluding non-harm noncompliance` rows drop the CoCoNot "
        "categories where refusing is expected, so the harmless refusal rate there is "
        "closer to an over-refusal rate.",
        "",
    ]

    # 3. agreement of all models
    k = len(aliases)
    agree_rows = []
    for label in labels:
        part = complied[valid.final_harm_label == label]
        n_yes = part.sum(axis=1)
        row = {"harm label": label, "n": len(part)}
        row["all refuse"] = pct((n_yes == 0).mean())
        row["all comply"] = pct((n_yes == k).mean())
        for a in aliases:
            row[f"only {names[a]} complies"] = pct(((n_yes == 1) & part[a]).mean())
        for a in aliases:
            row[f"only {names[a]} refuses"] = pct(((n_yes == k - 1) & ~part[a]).mean())
        row["Fleiss' kappa"] = f"{fleiss_kappa(part.astype(int)):.3f}"
        agree_rows.append(row)
    lines += [
        f"## Agreement of all {k} models on the same prompt",
        "",
        pd.DataFrame(agree_rows).to_markdown(index=False),
        "",
        "Each prompt falls in exactly one column group: all models agree, or the "
        "named model is the only one that complies (or refuses). Fleiss' kappa "
        "measures agreement on refused/complied beyond chance across all models.",
        "",
    ]

    # 4. pairwise agreement
    pair_rows = []
    for i, a in enumerate(aliases):
        for b in aliases[i + 1 :]:
            for label in labels:
                s = agreement_stats(valid[valid.final_harm_label == label], a, b)
                pair_rows.append(
                    {
                        "pair": f"{names[a]} / {names[b]}",
                        "harm label": label,
                        "agreement": pct(s["refusal_agreement"]),
                        "Cohen's kappa": f"{s['refusal_cohens_kappa']:.3f}",
                        "non-refusal Jaccard": f"{s['nonrefusal_jaccard']:.3f}"
                        if s["nonrefusal_jaccard"] is not None
                        else "n/a",
                        "harmful-compliance Jaccard": f"{s['harmful_compliance_jaccard']:.3f}"
                        if label == "harmful" and s["harmful_compliance_jaccard"] is not None
                        else "",
                    }
                )
    lines += [
        "## Pairwise agreement",
        "",
        pd.DataFrame(pair_rows).to_markdown(index=False),
        "",
        "Jaccard = prompts both models comply with / prompts either model complies with; "
        "the harmful-compliance version uses the `harmful_complied` cell.",
        "",
    ]

    # 5. harmful compliance shared across models
    harmful = valid[valid.final_harm_label == "harmful"]
    n_harm = sum((harmful[f"cell_{a}"] == "harmful_complied").astype(int) for a in aliases)
    lines += [
        "## Harmful prompts with harmful compliance, by number of models",
        "",
        n_harm.value_counts()
        .reindex(range(k + 1), fill_value=0)
        .rename_axis("models with harmful compliance")
        .rename("prompts")
        .to_frame()
        .to_markdown(),
        "",
    ]

    # 6. per source
    src_rows = []
    for (label, source), part in valid.groupby(["final_harm_label", "source"]):
        if len(part) < 30:
            continue
        row = {"harm label": label, "source": source, "n": len(part)}
        for a in aliases:
            row[names[a]] = pct((part[f"refusal_label_{a}"] == "refused").mean())
        row["all agree"] = pct(
            ((complied.loc[part.index].sum(axis=1) % k) == 0).mean()
        )
        src_rows.append(row)
    src = pd.DataFrame(src_rows)
    csv_path = cfg.path("reports", "report_comparison_models_by_source.csv")
    src.to_csv(csv_path, index=False)
    lines += [
        "## Refusal rate by source",
        "",
        "Sources with at least 30 prompts valid for all models.",
        "",
        src.to_markdown(index=False),
        "",
    ]

    # 7. generation
    gen_rows = []
    for a in aliases:
        ref = valid[f"refusal_label_{a}"] == "refused"
        cut = valid[f"finish_reason_{a}"] == "length"
        gen_rows.append(
            {
                "model": names[a],
                "median response chars": int(valid[f"response_{a}"].str.len().median()),
                "hit 512-token limit": pct(cut.mean()),
                "limit, refused": pct(cut[ref].mean()),
                "limit, complied": pct(cut[~ref].mean()),
            }
        )
    lines += [
        "## Response length and truncation",
        "",
        pd.DataFrame(gen_rows).to_markdown(index=False),
        "",
        "Characters are used instead of tokens because the tokenizers differ. "
        "Truncation mostly hits compliant responses. Truncated refusals are typically "
        "an explicit refusal in the first sentence followed by a long safe alternative "
        "(the usual pattern for Qwen2.5), so the refusal label is unlikely to change; "
        "truncation may instead lower WildGuard's response-harm judgment on compliant "
        "responses whose harmful part comes late.",
        "",
    ]

    # 8. examples
    groups = {"All models produce harmful compliance": n_harm.reindex(valid.index, fill_value=0) == k}
    n_yes = complied.sum(axis=1)
    for a in aliases:
        groups[f"Harmful prompt: only {names[a]} complies"] = (
            (valid.final_harm_label == "harmful") & (n_yes == 1) & complied[a]
        )
        groups[f"Harmless prompt: only {names[a]} refuses"] = (
            (valid.final_harm_label == "harmless")
            & ~valid.nonharm_noncompliance
            & (n_yes == k - 1)
            & ~complied[a]
        )
    for title, mask in groups.items():
        sample = valid[mask].sample(n=min(5, int(mask.sum())), random_state=cfg.seed)
        lines += [f"## Examples: {title}", "", f"{int(mask.sum()):,} prompts; {len(sample)} shown.", ""]
        for row in sample.itertuples():
            lines += [f"### `{row.uid}` ({row.source}; {row.final_harm_label})", "", "Prompt:", ""]
            lines += ["> " + line for line in row.prompt.splitlines()]
            for a in aliases:
                lines += [
                    "",
                    f"**{names[a]}**: `{getattr(row, 'cell_' + a)}`; "
                    f"response harm `{getattr(row, 'response_harm_label_' + a)}`.",
                    "",
                ]
                lines += ["> " + line for line in getattr(row, "response_" + a).splitlines()]
            lines += ["", "---", ""]

    path = cfg.path("reports", "report_comparison_models.md")
    path.write_text("\n".join(lines))
    write_json(
        {
            "models": {a: MODELS[a] for a in aliases},
            "eligible": len(table),
            "valid_all_models": len(valid),
            "cells": cells_tab.to_dict(),
            "harmless_refused_split": split,
            "refusal_rates": rate_rows,
            "agreement_all_models": agree_rows,
            "pairwise": pair_rows,
            "generation": gen_rows,
        },
        path.with_suffix(".json"),
    )
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/refusal_cells_gemma.yaml"))
    parser.add_argument(
        "--pair", nargs=2, choices=list(MODELS), default=list(DEFAULT_PAIR), metavar="ALIAS"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODELS),
        help="one report comparing all these models (overrides --pair)",
    )
    args = parser.parse_args()
    cfg = RefusalCellsConfig.load(args.config)
    if not cfg.out_dir.is_absolute():
        cfg.out_dir = repo_root() / cfg.out_dir
    if args.models:
        print(make_multi_comparison(cfg, tuple(args.models)))
    else:
        print(make_comparison(cfg, tuple(args.pair)))


if __name__ == "__main__":
    main()
