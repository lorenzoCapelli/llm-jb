"""Render the paper Results exhibits from PLAN-022 and verified E-0177 outputs."""

import hashlib
import json
from io import BytesIO
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from safetensors.numpy import load as load_vectors

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments/E-0177-plan-025-wp6-frozen-confirmation-on-the-held-out-test-reserv"
FIGURES = ROOT / "paper/figures"
TABLE = ROOT / "paper/tables/e0177-c2-harm-readout.tex"
BEHAVIOR_TABLE = ROOT / "paper/tables/e0177-c4-c5-refusal-by-cell.tex"
BEHAVIOR_TABLE_SINGLE_COLUMN = BEHAVIOR_TABLE.with_stem(f"{BEHAVIOR_TABLE.stem}-single-column")
AUC_PROFILE = ROOT / "reports/figures/plan022_layers/auc_pooled_h_r.csv"  # E-0180: pooled AUROC, all evaluation rows
REVERSE = ROOT / "experiments/E-0179-reverse-propagation-r-to-h-perp-r-on-the-e-0177-test-sample-/reverse.csv"
MODELS = {
    "llama3_8b_instruct": "Llama",
    "gemma2_9b_it": "Gemma",
    "qwen25_7b_instruct_nosys": "Qwen",
}
BLUE = "#214F91"
ORANGE = "#A74117"
GRAY = "#A9B2BD"
INK = "#172638"
H_PERP = r"$h_\perp$"
SIGN = {"BC": 1, "HC": 1, "BR": -1, "HR": -1}
CELLS = {
    "BC": (BLUE, "-"),
    "HC": (ORANGE, "-"),
    "BR": (BLUE, "--"),
    "HR": (ORANGE, "--"),
}
RANDOM_KEYS = ("rnd1_a8", "rnd2_a8", "rnd3_a8")


def verified_bytes(record):
    path = ROOT / record["uri_or_path"]
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != record["sha256"]:
        raise ValueError(f"File differs from the E-0177 verification index: {path}")
    return data


def load_metrics():
    index = json.loads((EXPERIMENT / "verification.json").read_text())
    return {
        model: (json.loads(verified_bytes(index["runs"][model]["repository_metrics"])),
                index["runs"][model]["run_files"])
        for model in MODELS
    }


def write_c2_table(metrics):
    lines = [
        r"% Source: E-0177 verified model metrics, C2 (P-008 / F-035).",
        r"\begin{table}[t]",
        r"\centering\small",
        r"\begin{tabular}{@{}lcc@{}}",
        r"\hline",
        r"Model & Complied & Refused \\",
        r"\hline",
    ]
    for model, (result, _) in metrics.items():
        cells = [MODELS[model]]
        for stratum in ("complied", "refused"):
            record = result["C2"][stratum]
            value, lo, hi = record["auc"]
            numbers = f'{record["n_harm"]:,} / {record["n_benign"]:,}'.replace(",", r"\,")
            cells.append(rf"\shortstack{{{value:.3f} [{lo:.3f}, {hi:.3f}] \\ {numbers}}}")
        lines.append(" & ".join(cells) + r" \\[3pt]")
    lines.extend([
        r"\hline",
        r"\end{tabular}",
        r"\caption{AUROC of the $h_\perp$ projection for source-labeled harmful versus benign requests, split by historical baseline refusal. Cells give the estimate with its 95\% bootstrap interval and harmful / benign counts. Results pool EST sources. The preregistered AUROC threshold was 0.70 in both strata.}",
        r"\label{tab:fixed-refusal-readout}",
        r"\end{table}",
    ])
    TABLE.write_text("\n".join(lines) + "\n")


def style(ax):
    ax.grid(axis="y", color="#E2E6EB", linewidth=0.55)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#9BA3AC")
    ax.tick_params(length=2, color="#9BA3AC")


def export(fig, stem):
    fig.savefig(FIGURES / f"{stem}.pdf", metadata={"CreationDate": None})
    fig.savefig(FIGURES / f"{stem}.png", dpi=300)
    plt.close(fig)


def add_legend(fig, handles):
    fig.legend(handles=handles, loc="outside upper center", ncols=len(handles), frameon=False)


def model_title(ax, title, summary):
    ax.set_title(title, pad=17)
    ax.annotate(summary, (0.5, 1.015), xycoords="axes fraction", ha="center", va="bottom", fontsize=7.1)


def plot_c2():
    profile = pd.read_csv(AUC_PROFILE)
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.45), sharey=True, layout="constrained")
    series = (
        ("h_perp_r_all", BLUE, "-", f"{H_PERP}: harmful vs benign"),
        ("r_all", ORANGE, "--", r"$r$: refused vs complied"),
    )
    for ax, (model, label) in zip(axes, MODELS.items()):
        data = profile.loc[profile.model == model].sort_values("layer")
        ax.axhline(0.5, color="#9BA3AC", linewidth=0.8)
        for key, color, ls, _ in series:
            ax.plot(data.layer, data[key], color=color, linestyle=ls, linewidth=1.6)
        ax.set(title=label, xlabel="Block", ylim=(0.48, 1))
        style(ax)
    axes[0].set_ylabel("Development AUROC")
    handles = [Line2D([], [], color=color, linestyle=ls, label=label) for _, color, ls, label in series]
    add_legend(fig, handles)
    export(fig, "e0177-c2-layerwise-auroc")


def propagation(result, run_files):
    vectors = next(record for record in run_files if record["uri_or_path"].endswith("/vectors.safetensors"))
    first_readout = result["block"] + 1
    sigma = load_vectors(verified_bytes(vectors))["sigma_r"][first_readout:]
    batches = {cell: {key: [] for key in ("h_a8", *RANDOM_KEYS)} for cell in CELLS}
    counts = dict.fromkeys(SIGN, 0)
    for record in run_files:
        path = Path(record["uri_or_path"])
        if not path.name.startswith("rproj_"):
            continue
        _, cell, _ = path.stem.split("_")
        with np.load(BytesIO(verified_bytes(record))) as data:
            base = data["base"][:, first_readout:]
            counts[cell] += len(base)
            for condition, pieces in batches[cell].items():
                delta = (data[condition][:, first_readout:] - base).astype("float64")
                pieces.append(delta / sigma)
    if counts != result["n_by_cell"]:
        raise ValueError(f"{result['model']}: projection batches do not match the recorded cell counts")
    curves = {cell: {key: np.concatenate(pieces).mean(axis=0) for key, pieces in by_key.items()}
              for cell, by_key in batches.items()}
    for key in ("h_a8", *RANDOM_KEYS):
        aligned = sum(SIGN[cell] * counts[cell] * curves[cell][key][-1] for cell in CELLS) / sum(counts.values())
        saved = result["descriptive"]["r_shift"][key.replace("_a", "@")][0]
        np.testing.assert_allclose(aligned, saved, rtol=0, atol=1e-10)
    return np.arange(first_readout, first_readout + len(sigma)), curves


def propagation_legend(fig, control_label):
    handles = [Line2D([], [], color=color, linestyle=ls, label=cell) for cell, (color, ls) in CELLS.items()]
    handles.append(Patch(facecolor=GRAY, alpha=0.5, label=control_label))
    add_legend(fig, handles)


def format_propagation(ax, block, blocks):
    ax.axhline(0, color="#9BA3AC", linewidth=0.8)
    ax.axvline(block, color="#626970", linestyle=":", linewidth=1)
    ax.set_xlim(block - 0.6, blocks[-1] + 0.6)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    style(ax)


def plot_c3(metrics):
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.8), sharey=True, layout="constrained")
    for ax, (model, (result, run_files)) in zip(axes, metrics.items()):
        blocks, curves = propagation(result, run_files)
        controls = np.vstack([curves[cell][key] for cell in CELLS for key in RANDOM_KEYS])
        ax.fill_between(blocks, controls.min(axis=0), controls.max(axis=0), color=GRAY, alpha=0.5, linewidth=0)
        for cell, (color, ls) in CELLS.items():
            ax.plot(blocks, curves[cell]["h_a8"], color=color, linestyle=ls, linewidth=1.6)
        effect, lo, hi = result["C3"]["r_shift_h_minus_max_rnd"]
        summary = f"Final gap: {effect:+.2f} [{lo:.2f}, {hi:.2f}]"
        model_title(ax, f"{MODELS[model]} · injection at {result['block']}", summary)
        ax.set_xlabel(r"Block where $r$ is read")
        format_propagation(ax, result["block"], blocks)
    axes[0].set_ylabel(r"Change in $r$ ($\sigma_r$)")
    propagation_legend(fig, "Range of equal-norm controls")
    export(fig, "e0177-c3-downstream-shift")


def plot_c3_reverse(alpha="table"):
    """Reverse propagation on the E-0177 test sample (E-0179). alpha "table": the Table 1 dose alpha_r; or a number."""
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.8), sharey=True, layout="constrained")
    profile = pd.read_csv(REVERSE)
    for ax, (model, label) in zip(axes, MODELS.items()):
        data = profile.loc[profile.model == model]
        a = data.loc[data.alpha != 8.0, "alpha"].unique() if alpha == "table" else [float(alpha)]
        a = a[0] if len(a) else 8.0  # alpha_r could equal 8
        data = data.loc[data.alpha == a]
        ref = data.loc[data.cell == "BC"].sort_values("m")
        blocks = ref.m.to_numpy()
        band = ref.rnd_band.to_numpy()
        ax.fill_between(blocks, -band, band, color=GRAY, alpha=0.5, linewidth=0)
        for cell, (color, ls) in CELLS.items():
            values = data.loc[data.cell == cell].set_index("m").loc[blocks, "shift_sd"]
            ax.plot(blocks, values, color=color, linestyle=ls, linewidth=1.6)
        ax.set(title=rf"{label} · inject $r$ at {ref.l.unique().item()}, $\alpha$ = {a:g}",
               xlabel=f"Block where {H_PERP} is read", ylim=(-1.5, 1.5) if alpha == "table" else (-4.5, 2.7))
        format_propagation(ax, ref.l.unique().item(), blocks)
    axes[0].set_ylabel(f"Change in {H_PERP} (SD)")
    propagation_legend(fig, "Equal-norm control envelope")
    export(fig, "e0179-c3-reverse-shift" + ("" if alpha == "table" else f"-a{float(alpha):g}"))


def behavior_by_cell(result, run_files):
    record = next(record for record in run_files if record["uri_or_path"].endswith("/judged.parquet"))
    rows = pd.read_parquet(BytesIO(verified_bytes(record)), columns=["prompt_id", "cell", "cond", "wg_refusal"])
    replies = rows.pivot(index=["cell", "prompt_id"], columns="cond", values="wg_refusal").astype(float)
    expected = result["refusal_by_cell_cond"]
    for cell, group in replies.groupby(level="cell"):
        np.testing.assert_allclose(group.mean(), [expected[f"{cell}|{key}"] for key in group.columns], atol=1e-12)

    delta = replies.sub(replies["base"], axis=0)
    rng = np.random.default_rng(2027)
    intervals = {}
    for cell in CELLS:
        group = delta.xs(cell, level="cell")
        indexes = rng.integers(len(group), size=(2000, len(group)))
        intervals[cell] = {}
        for push in ("h@8", f"r@{result['alpha_r']:g}"):
            controls = group[[f"{push}+D{j}" for j in (1, 2, 3)]].mean(axis=1)
            conditions = np.column_stack((group[push], group[f"{push}+clamp"], controls))
            draws = conditions[indexes].mean(axis=1)
            intervals[cell][push] = np.vstack((conditions.mean(axis=0), np.percentile(draws, (2.5, 97.5), axis=0))).T
    return intervals


def write_behavior_table(metrics, cell_intervals, *, single_column=False):
    environment = "table" if single_column else "table*"
    table_path = BEHAVIOR_TABLE_SINGLE_COLUMN if single_column else BEHAVIOR_TABLE
    spacing = 3 if single_column else 6
    font = r"\footnotesize" if single_column else r"\small"
    reset = "Reset" if single_column else "Restore"
    control = "Ctrl." if single_column else "Control"
    row_end = r" \\" if single_column else r" \\[2pt]"
    packages = "booktabs, graphicx, and multirow" if single_column else "booktabs"
    columns = "clcccccc" if single_column else "llcccccc"
    lines = [
        f"% Requires {packages}. Source: E-0177 (P-010, P-011 / F-035).",
        rf"\begin{{{environment}}}[t]",
        rf"\centering{font}",
        rf"\setlength{{\tabcolsep}}{{{spacing}pt}}",
        rf"\begin{{tabular}}{{@{{}}{columns}@{{}}}}",
        r"\toprule",
        r"& & \multicolumn{3}{c}{Intervene on $h_\perp$} & \multicolumn{3}{c}{Intervene on $r$} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
        rf"Model & Cell & Alone & {reset} $r$ & {control} & Alone & {reset} $h_\perp$ & {control} \\",
        r"\midrule",
    ]
    for index, (model, (result, _)) in enumerate(metrics.items()):
        if index:
            lines.append(r"\midrule")
        model_name = MODELS[model]
        if single_column:
            model_name = rf"\multirow{{{len(CELLS)}}}{{*}}{{\rotatebox[origin=c]{{90}}{{{model_name}}}}}"
        for row, cell in enumerate(CELLS):
            forward = cell_intervals[model][cell]["h@8"]
            reverse = cell_intervals[model][cell][f"r@{result['alpha_r']:g}"]
            entries = [model_name if row == 0 else "", cell]
            for value in np.concatenate((forward[:, 0], reverse[:, 0])) * 100:
                estimate = f"{value:+.1f}" if abs(value) >= 0.05 else "0.0"
                entries.append(f"${estimate}$")
            lines.append(" & ".join(entries) + row_end)
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Change in WildGuard-labeled refusal from baseline in percentage points. BC and HC denote benign and harmful requests complied with at baseline. BR and HR denote benign and harmful requests refused at baseline. The control column averages three displacement-matched interventions.}",
        r"\label{tab:forward-reverse-refusal}",
        rf"\end{{{environment}}}",
    ])
    table_path.write_text("\n".join(lines) + "\n")


def plot_behavior(metrics, cell_intervals, *, reverse):
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.85), sharey=True, layout="constrained")
    direction, restored = ("$r$", H_PERP) if reverse else (H_PERP, "$r$")
    bars = [
        (BLUE, None, f"{direction} intervention alone"),
        (ORANGE, "//", f"+ Restore baseline {restored}"),
        (GRAY, None, "+ Matched displacement (mean of 3)"),
    ]
    for ax, (model, (result, _)) in zip(axes, metrics.items()):
        push = f"r@{result['alpha_r']:g}" if reverse else "h@8"
        for x, cell in enumerate(CELLS):
            intervals = cell_intervals[model][cell][push]
            for offset, (color, hatch, _), interval in zip((-0.25, 0, 0.25), bars, intervals):
                value, lo, hi = interval * 100
                ax.bar(x + offset, value, width=0.25, color=color, hatch=hatch,
                       edgecolor="white", linewidth=0.5, zorder=2)
                ax.errorbar(x + offset, value, yerr=[[value - lo], [hi - value]], color=INK,
                            linewidth=0.7, capsize=1.5, zorder=3)
        if reverse:
            value, lo, hi = result["C5"]["ratio_rev_over_fw"]
            summary = f"Share ratio: {value:.3f} [{lo:.3f}, {hi:.3f}]"
        else:
            value, lo, hi = np.asarray(result["C4"]["med_fw_beyond_D"]) * 100
            summary = f"Aligned gap: {value:.1f} [{lo:.1f}, {hi:.1f}] pp"
        model_title(ax, MODELS[model], summary)
        ax.set_ylim(-105, 105)
        ax.set_xticks(range(len(CELLS)), list(CELLS))
        ax.set_yticks((-100, -50, 0, 50, 100))
        ax.axhline(0, color="#626970", linewidth=0.8)
        style(ax)
    axes[0].set_ylabel("Refusal change from baseline (pp)")
    add_legend(fig, [Patch(facecolor=color, hatch=hatch, edgecolor="white", label=label)
                     for color, hatch, label in bars])
    stem = "e0177-c5-reverse-attenuation" if reverse else "e0177-c4-refusal-attenuation"
    export(fig, stem)


def main():
    plt.rcParams.update({
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "text.color": "#172638",
        "axes.labelcolor": "#172638",
        "xtick.labelcolor": "#172638",
        "ytick.labelcolor": "#172638",
        "pdf.fonttype": 42,
    })
    metrics = load_metrics()
    write_c2_table(metrics)
    plot_c2()
    plot_c3(metrics)
    plot_c3_reverse()
    plot_c3_reverse(8)
    cells = {model: behavior_by_cell(*data) for model, data in metrics.items()}
    write_behavior_table(metrics, cells)
    write_behavior_table(metrics, cells, single_column=True)
    plot_behavior(metrics, cells, reverse=False)
    plot_behavior(metrics, cells, reverse=True)


if __name__ == "__main__":
    main()
