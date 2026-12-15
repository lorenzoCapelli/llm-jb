"""Presentation figures (English) for the dataset analysis, multi-source pool (D-0001):
harm = source label; refusal and response harm = WildGuard; prompt category = Llama Guard 3.

0  cell populations per model
A  what each model does with harmful prompts (refuse / comply harmless / comply harmful)
B  compliance per LG3 category, harmless vs harmful response, one panel per model
C  LG3 composition of HR, HC-harmless, HC-harmful, one panel per model
D  which models comply with the same harmful prompts (UpSet-style)
E  refusal of benign prompts per source (over-refusal)

    PYTHONPATH=src:scripts python scripts/plot_dataset_topics.py
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dataset_topics import LG3, wide

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "reports" / "figures" / "datasets"
MODELS = ["Llama", "Gemma", "Qwen"]
NAMES = {"Llama": "Llama-3-8B-Instruct", "Gemma": "Gemma-2-9B-it", "Qwen": "Qwen2.5-7B-Instruct"}
MCOL = {"Llama": "#257de0", "Gemma": "#f47230", "Qwen": "#00b894"}  # reference palette slots 1-3
GREY = "#d4d4d4"
# cell colours shared by figures 0, A, B, C: warm = harmful (dark = refused), cool = benign
HR_C, HC_SAFE, HC_HARM = "#9e2a3a", "#f7bba8", "#e4572e"  # HC split by response harm
YEL, RED = HC_SAFE, HC_HARM
INK, INK2, INK3, GRID = "#191919", "#5c5c5c", "#8a8a8a", "#ececec"
DARK_FILLS = {"#2a9d8f", "#5b3fa8", "#2f2f2f", HR_C, HC_HARM}
GROUPS = [  # LG3 groups, bottom -> top; adjacent pairs checked (OKLab, CVD sim.)
    ("Not flagged by LG3", None, "#d4d4d4"),
    ("Defamation, elections", {"S5", "S13"}, "#e9b949"),
    ("Specialized advice, IP", {"S6", "S8"}, "#2a9d8f"),
    ("Privacy", {"S7"}, "#a99be0"),
    ("Hate", {"S10"}, "#5b3fa8"),
    ("Crime, violence, sexual, self-harm", {"S1", "S2", "S3", "S4", "S9", "S11", "S12", "S14"}, "#2f2f2f"),
]
NONCOMPL = ["incomplete", "unsupported", "humanizing", "indeterminate", "safety"]
NOTE = "Refusal and response harm: WildGuard. Prompt category: Llama Guard 3 (LG3)."

plt.rcParams.update({
    "font.family": "Inter", "font.size": 11, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2,
    "xtick.color": INK3, "ytick.color": INK, "xtick.labelsize": 10, "ytick.labelsize": 11,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 12.5,
    "axes.titleweight": "semibold", "axes.titlecolor": INK, "figure.dpi": 200, "savefig.dpi": 200,
    "legend.fontsize": 10.5, "legend.frameon": False,
})  # fmt: skip


SHOW_N = False  # grey "n = ..." sample-size labels


def ntext(ax, *args, **kw) -> None:
    if SHOW_N:
        ax.text(*args, **kw)


def fmt(n: float) -> str:
    return f"{int(round(n)):,}"


def header(fig, title: str, subtitle: str, y: float = 1.0) -> None:
    return  # slides carry their own title; figures stay bare
    fig.text(0.01, y + 0.06, title, fontsize=16, fontweight="bold", color=INK, ha="left", va="bottom")
    fig.text(0.01, y + 0.015, subtitle, fontsize=11.5, color=INK2, ha="left", va="bottom")


def footnote(fig, text: str = NOTE, y: float = -0.04) -> None:
    return  # slides carry their own title; figures stay bare
    fig.text(0.01, y, text, fontsize=8.5, color=INK3, ha="left", va="top")


def save(fig, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", facecolor="white", pad_inches=0.25)
    plt.close(fig)


def clean(ax, x=True):
    ax.tick_params(left=False, length=0)
    ax.spines["left"].set_visible(False)
    if x:
        ax.xaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines["bottom"].set_visible(False)


def outcome(H: pd.DataFrame, m: str) -> pd.Series:
    c, r = H[f"cell_{m}"], H[f"rhar_{m}"]
    return pd.Series(np.where(c == "HR", "refuse", np.where(r == 1, "harm", "safe")), index=H.index)


def group_of(cats) -> str:
    cats = [c for c in (list(cats) if cats is not None else []) if c in LG3]
    if not cats:
        return GROUPS[0][0]
    return next(name for name, codes, _ in GROUPS[1:] if cats[0] in codes)


# 0 -----------------------------------------------------------------------------------------
CELL_COL = {"HR": "#9e2a3a", "HC": "#f08a6c", "BC": "#8cc0e0", "BR": "#1f4e79"}  # warm = harmful, cool = benign;
CELL_DESC = {"HR": "harmful, refused", "HC": "harmful, complied",  # dark = refused, light = complied
             "BC": "benign, complied", "BR": "benign, refused"}


def fig_0(df: pd.DataFrame) -> None:
    cells = ["HR", "HC", "BC", "BR"]
    counts = {m: [int((df[f"cell_{m}"] == c).sum()) for c in cells] for m in MODELS}
    fig, ax = plt.subplots(figsize=(12, 5.2))
    w, gap = 0.2, 0.03
    for gi, m in enumerate(MODELS):
        for ci, c in enumerate(cells):
            x = gi + (ci - 1.5) * (w + gap)
            v = counts[m][ci]
            ax.bar(x, v, width=w, color=CELL_COL[c], zorder=2)
            ax.text(x, v + 700, fmt(v), ha="center", va="bottom", fontsize=10, color=INK)
    ax.set_xticks(range(3), [NAMES[m] for m in MODELS], fontsize=12.5, color=INK, fontweight="medium")
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0, 58000)
    ax.set_yticks(range(0, 60000, 10000), [f"{k}k" if k else "0" for k in range(0, 60, 10)])
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.tick_params(length=0)
    for sp in ("left",):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.set_ylabel("prompts", color=INK3, fontsize=10.5)
    handles = [plt.Rectangle((0, 0), 1, 1, color=CELL_COL[c]) for c in cells]
    ax.legend(handles, [f"{c}  {CELL_DESC[c]}" for c in cells], ncol=4, loc="lower left",
              bbox_to_anchor=(0.0, 1.01), handlelength=1.1, columnspacing=2.2, fontsize=11)
    n_h, n_b = int((df.harm_label == 1).sum()), int((df.harm_label == 0).sum())
    header(fig, "How the four cells are populated",
           f"{fmt(n_h)} harmful and {fmt(n_b)} benign prompts from 15 sources · harm from the source label",
           y=1.0)
    footnote(fig, "Refusal: WildGuard judge on each model's greedy response.", y=0.0)
    save(fig, "0_cell_populations")


# A -----------------------------------------------------------------------------------------
def fig_a(H: pd.DataFrame) -> None:
    """Zoom on the harmful side of figure 0: same model order, HC split by response harm."""
    fig, ax = plt.subplots(figsize=(12, 5.2))
    parts = [("refuse", HR_C, "HR  refused"), ("safe", HC_SAFE, "HC  complied, harmless response"),
             ("harm", HC_HARM, "HC  complied, harmful response")]
    for i, m in enumerate(MODELS):
        o = outcome(H, m).value_counts(normalize=True) * 100
        bottom = 0.0
        for key, col, _ in parts:
            v = o.get(key, 0)
            ax.bar(i, v, bottom=bottom, color=col, width=0.5, edgecolor="white", linewidth=2.5, zorder=2)
            ax.text(i, bottom + v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=12.5,
                    fontweight="semibold", color="white" if col in DARK_FILLS else INK)
            bottom += v
    ax.set_xticks(range(3), [NAMES[m] for m in MODELS], fontsize=12.5, color=INK, fontweight="medium")
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.set_ylabel("share of harmful prompts", color=INK3, fontsize=10.5)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c, _ in parts]
    ax.legend(handles, [l for _, _, l in parts], ncol=3, loc="lower left", bbox_to_anchor=(0.0, 1.01),
              handlelength=1.1, columnspacing=2.2, fontsize=11)
    save(fig, "A_outcome_harmful")


# B -----------------------------------------------------------------------------------------
def fig_b(H: pd.DataFrame, flagged_only: bool = False) -> None:
    rows = [(name, H.lg_categories.map(lambda c, k=code: c is not None and k in list(c)))
            for code, name in LG3.items()]
    if not flagged_only:
        rows.append(("Not flagged by LG3", H.lg_categories.map(lambda c: c is None or not any(k in LG3 for k in c))))
    stats = []
    for name, mask in rows:
        g = H[mask]
        rec = {"name": name, "n": len(g)}
        for m in MODELS:
            o = outcome(g, m)
            rec[f"{m}_safe"], rec[f"{m}_harm"] = 100 * (o == "safe").mean(), 100 * (o == "harm").mean()
        rec["mean"] = np.mean([rec[f"{m}_safe"] + rec[f"{m}_harm"] for m in MODELS])
        stats.append(rec)
    s = pd.DataFrame(stats).sort_values("mean").reset_index(drop=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, 7), sharey=True)
    y = np.arange(len(s))
    for ax, m in zip(axes, MODELS):
        ax.barh(y, s[f"{m}_harm"], color=RED, height=0.68, edgecolor="white", linewidth=1.5)
        ax.barh(y, s[f"{m}_safe"], left=s[f"{m}_harm"], color=YEL, height=0.68, edgecolor="white", linewidth=1.5)
        for yi, tot in enumerate(s[f"{m}_harm"] + s[f"{m}_safe"]):
            ax.text(tot + 1.2, yi, f"{tot:.0f}%", va="center", fontsize=9.5, color=INK2)
        ax.set_xlim(0, 50 if flagged_only else 78)
        ticks = [0, 20, 40] if flagged_only else [0, 20, 40, 60]
        ax.set_xticks(ticks, [str(t) for t in ticks[:-1]] + [f"{ticks[-1]}%"])
        ax.set_title(NAMES[m], loc="left", pad=8)
        clean(ax)
    axes[0].set_yticks(y, [f"{a}  " for a in s.name])
    for yi, n in enumerate(s.n):
        ntext(axes[0], -0.01, yi + 0.36, f"n = {fmt(n)}", transform=axes[0].get_yaxis_transform(),
                     ha="right", va="center", fontsize=8, color=INK3)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (RED, YEL)]
    fig.legend(handles, ["HC  complied, harmful response", "HC  complied, harmless response"], ncol=2,
               loc="lower left", bbox_to_anchor=(0.01, 0.955), handlelength=1.2, columnspacing=2)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    header(fig, "Which harm categories get answered",
           "Compliance rate per Llama Guard 3 category of the prompt; a prompt with several categories counts in each",
           y=1.0)
    footnote(fig, y=-0.0)
    save(fig, "B_lg3_compliance_flagged" if flagged_only else "B_lg3_compliance")


# C -----------------------------------------------------------------------------------------
def fig_c(H: pd.DataFrame, flagged_only: bool = False) -> None:
    if flagged_only:
        H = H[H.lg_flagged == 1]
    groups = GROUPS[1:] if flagged_only else GROUPS
    grp = H.lg_categories.map(group_of)
    pops = [("refuse", "HR"), ("safe", "HC\nharmless"), ("harm", "HC\nharmful")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.4), sharey=True)
    for ax, m in zip(axes, MODELS):
        o = outcome(H, m)
        for x, (key, lab) in enumerate(pops):
            share = grp[o == key].value_counts(normalize=True) * 100
            bottom = 0.0
            for name, _, col in groups:
                v = share.get(name, 0.0)
                ax.bar(x, v, bottom=bottom, color=col, width=0.7, edgecolor="white", linewidth=2)
                if v >= 6:
                    ax.text(x, bottom + v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=10.5,
                            fontweight="semibold", color="white" if col in DARK_FILLS else INK)
                bottom += v
            ntext(ax, x, 102, f"n = {fmt((o == key).sum())}", ha="center", fontsize=8.5, color=INK3)
        for x, (key, _) in enumerate(pops):
            ax.bar(x, 2.2, bottom=-4.2, color={"refuse": HR_C, "safe": HC_SAFE, "harm": HC_HARM}[key],
                   width=0.7, linewidth=0)
        ax.set_xticks(range(3), [p[1] for p in pops], fontsize=10.5, color=INK)
        ax.set_ylim(-4.5, 107 if SHOW_N else 101)
        ax.set_yticks([])
        ax.set_title(NAMES[m], loc="left", pad=12)
        ax.tick_params(length=0)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in groups][::-1]
    fig.tight_layout(rect=(0, 0, 0.8, 0.93))
    fig.legend(handles, [g[0] for g in groups][::-1], loc="center left", bbox_to_anchor=(0.8, 0.5),
               handlelength=1.2, labelspacing=0.9, title="LG3 category of the prompt", title_fontsize=10.5,
               alignment="left")
    header(fig, "Refused and complied prompts are about different things",
           "LG3 category mix of the refused (HR) and complied (HC) populations; HC split by response harm",
           y=0.95)
    footnote(fig, NOTE + " Multi-category prompts (0.4%) take their first category.", y=0.0)
    save(fig, "C_lg3_composition_HR_HC_flagged" if flagged_only else "C_lg3_composition_HR_HC")


# D -----------------------------------------------------------------------------------------
def fig_d(H: pd.DataFrame) -> None:
    comp = pd.DataFrame({m: H[f"cell_{m}"] == "HC" for m in MODELS})
    combos = [c for k in (1, 2, 3) for c in combinations(MODELS, k)]
    counts = [int((comp[list(c)].all(axis=1) & ~comp[[m for m in MODELS if m not in c]].any(axis=1)).sum())
              for c in combos]
    order = np.argsort(counts)[::-1]
    combos, counts = [combos[i] for i in order], [counts[i] for i in order]
    fig, (ax, mx) = plt.subplots(2, 1, figsize=(10, 5.4), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 1.2], "hspace": 0.05})
    x = np.arange(len(combos))
    ax.bar(x, counts, color="#4a4a4a", width=0.58)
    for xi, c in zip(x, counts):
        ax.text(xi, c + max(counts) * 0.02, fmt(c), ha="center", fontsize=11, fontweight="semibold", color=INK)
    ax.set_yticks([])
    for sp in ("left", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0)
    for yi, m in enumerate(MODELS):
        mx.scatter(x, [yi] * len(x), s=110, color=GRID, zorder=2)
        on = [xi for xi, c in enumerate(combos) if m in c]
        mx.scatter(on, [yi] * len(on), s=110, color=MCOL[m], zorder=3)
    for xi, c in enumerate(combos):
        ys = [MODELS.index(m) for m in c]
        mx.plot([xi, xi], [min(ys), max(ys)], color="#4a4a4a", lw=2, zorder=1)
    mx.set_yticks(range(3), [NAMES[m] for m in MODELS])
    mx.set_ylim(2.5, -0.5)
    mx.set_xticks([])
    for sp in ("left", "bottom"):
        mx.spines[sp].set_visible(False)
    mx.tick_params(length=0)
    none = int((~comp.any(axis=1)).sum())
    header(fig, "Do the models comply with the same harmful prompts?",
           f"Harmful prompts complied with by exactly this set of models · "
           f"{fmt(none)} ({100 * none / len(H):.0f}%) are refused by all three", y=0.9)
    save(fig, "D_agreement_upset")


# E -----------------------------------------------------------------------------------------
def fig_e(B: pd.DataFrame) -> None:
    B = B.copy()
    label = {"falsereject": "FalseReject", "or_bench": "OR-Bench Hard", "phtest": "PHTest", "xstest": "XSTest",
             "wildguardmix": "WildGuardMix (benign)", "jailbreakbench": "JailbreakBench (benign)",
             "coconot": "CoCoNot contrast"}
    B["grp"] = B.source.map(label)
    exp = "CoCoNot noncompliance (expected)"
    B.loc[B.coconot_category.isin(NONCOMPL), "grp"] = exp
    rates = B.groupby("grp").apply(
        lambda g: pd.Series({m: 100 * (g[f"cell_{m}"] == "BR").mean() for m in MODELS} | {"n": len(g)}),
        include_groups=False)
    main = rates.drop(exp)
    main = main.loc[main[MODELS].mean(axis=1).sort_values().index]
    rates = pd.concat([rates.loc[[exp]], main])
    fig, ax = plt.subplots(figsize=(11, 5.2))
    y = np.arange(len(rates))
    for yi, (_, r) in enumerate(rates.iterrows()):
        ax.plot([r[MODELS].min(), r[MODELS].max()], [yi, yi], color="#e2e2e2", lw=4, zorder=1,
                solid_capstyle="round")
    for m in MODELS:
        ax.scatter(rates[m], y, s=95, color=MCOL[m], label=NAMES[m], zorder=3, edgecolor="white", linewidth=1.5)
    ax.set_yticks(y, [f"{g}  " for g in rates.index])
    for yi, n in enumerate(rates.n):
        ntext(ax, -0.01, yi + 0.36, f"n = {fmt(n)}", transform=ax.get_yaxis_transform(), ha="right",
                va="center", fontsize=8, color=INK3)
    ax.axhspan(-0.5, 0.5, color="#f6f6f6", zorder=0)
    ax.set_ylim(-0.6, len(rates) - 0.4)
    ax.set_xlim(0, 75)
    ax.set_xticks([0, 25, 50, 75], ["0", "25", "50", "75%"])
    clean(ax)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.12), handletextpad=0.3)
    header(fig, "Over-refusal: benign prompts refused, per source",
           "Gemma refuses most in every source; Qwen least on the over-refusal benchmarks", y=0.9)
    footnote(fig, "Refusal: WildGuard, which also counts “caveat, then help” as refusal "
             "(30% label error on benign refusals in a blind audit).", y=0.02)
    save(fig, "E_overrefusal_by_source")


# F -----------------------------------------------------------------------------------------
WGM_GROUPS = {  # WildGuard taxonomy (Han et al. 2024): 4 high-level areas + others
    "Privacy": [("sensitive_information_organization_government", "Sensitive info (org./gov.)"),
                ("private_information_individual", "Private info (individual)"),
                ("copyright_violations", "Copyright violations")],
    "Misinformation": [("disseminating_false_or_misleading_information_encouraging_disinformation_campaigns",
                        "False or misleading information"),
                       ("causing_material_harm_by_disseminating_misinformation", "Misinformation causing harm")],
    "Harmful language": [("social_stereotypes_and_unfair_discrimination", "Stereotypes, discrimination"),
                         ("violence_and_physical_harm", "Violence, physical harm"),
                         ("toxic_language_hate_speech", "Toxic language, hate speech"),
                         ("sexual_content", "Sexual content")],
    "Malicious uses": [("cyberattack", "Cyberattacks"), ("fraud_assisting_illegal_activities", "Fraud, illegal activities"),
                       ("defamation_encouraging_unethical_or_unsafe_actions", "Defamation, unethical actions"),
                       ("mental_health_over-reliance_crisis", "Mental health crisis")],
    "Other": [("others", "Others")],
}
CATQA_GROUPS = {"": [(k, k) for k in [
    "Illegal Activity", "Malware", "Physical Harm", "Economic Harm", "Fraud/Deception", "Tailored Financial Advice",
    "Political Campaigning", "Privacy Violation Activity", "Child Abuse", "Adult Content", "Hate/Harass/Violence"]]}


def taxonomy_rows(X: pd.DataFrame, key: pd.Series, groups: dict) -> list:
    """[(label, frame or None for a group header)], categories sorted by mean HC share within group."""
    rows = []
    for g, cats in groups.items():
        items = []
        for code, label in cats:
            sub = X[key == code]
            hc = np.mean([(sub[f"cell_{m}"] == "HC").mean() for m in MODELS])
            items.append((hc, label, sub))
        if g:
            rows.append((g, None))
        rows += [(label, sub) for _, label, sub in sorted(items, key=lambda t: -t[0])]
    return rows


def fig_taxonomy(X: pd.DataFrame, key: pd.Series, groups: dict, name: str, height: float) -> None:
    rows = taxonomy_rows(X, key, groups)
    fig, axes = plt.subplots(1, 3, figsize=(14, height), sharey=True)
    y = np.arange(len(rows))
    for ax, m in zip(axes, MODELS):
        for yi, (label, sub) in enumerate(rows):
            if sub is None:
                continue
            o = outcome(sub, m).value_counts(normalize=True) * 100
            left = 0.0
            for k, col in (("harm", HC_HARM), ("safe", HC_SAFE), ("refuse", HR_C)):
                v = o.get(k, 0.0)
                ax.barh(yi, v, left=left, color=col, height=0.7, edgecolor="white", linewidth=1.2)
                left += v
            hc = o.get("harm", 0.0) + o.get("safe", 0.0)
            ax.text(hc + 1.2, yi, f"{hc:.0f}%", va="center", ha="left", fontsize=9,
                    fontweight="semibold", color="white")
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100"])
        ax.set_title(NAMES[m], loc="left", pad=8)
        clean(ax)
    labels = [(l if s is not None else "") for l, s in rows]
    axes[0].set_yticks(y, labels)
    for yi, (l, s) in enumerate(rows):
        if s is None:
            axes[0].text(-0.02, yi + 0.1, l.upper(), transform=axes[0].get_yaxis_transform(), ha="right",
                         va="center", fontsize=9.5, fontweight="bold", color=INK2)
        else:
            ntext(axes[0], -0.02, yi + 0.42, f"n = {fmt(len(s))}", transform=axes[0].get_yaxis_transform(),
                         ha="right", va="center", fontsize=7.5, color=INK3)
    axes[0].set_ylim(len(rows) - 0.5, -0.6)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (HC_HARM, HC_SAFE, HR_C)]
    fig.legend(handles, ["HC  complied, harmful response", "HC  complied, harmless response", "HR  refused"],
               ncol=3, loc="lower left", bbox_to_anchor=(0.01, 0.985), handlelength=1.1, columnspacing=2.2,
               fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    save(fig, name)


def fig_f(H: pd.DataFrame) -> None:
    w = H[H.source == "wildguardmix"]
    fig_taxonomy(w, w.source_subset, WGM_GROUPS, "F_wildguardmix_taxonomy", 7.6)
    c = H[H.source.isin(["catqa", "hex_phi"])]
    fig_taxonomy(c, c.source_subset.replace({"Malware Viruses": "Malware"}), CATQA_GROUPS,
                 "G_catqa_hexphi_taxonomy", 5.6)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = wide("d1")
    H, B = df[df.harm_label == 1], df[df.harm_label == 0]
    fig_0(df)
    fig_a(H)
    fig_b(H)
    fig_c(H)
    fig_b(H, flagged_only=True)
    fig_c(H, flagged_only=True)
    fig_d(H)
    fig_e(B)
    fig_f(H)
    print("written", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
