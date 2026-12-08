import matplotlib.pyplot as plt
import numpy as np

BLUE = "#627f91"
RED = "#a45143"


def axes(xlabel="", ylabel="", square=False):
    fig, ax = plt.subplots(figsize=(4.1, 3.6), layout="constrained")
    ax.set(xlabel=xlabel, ylabel=ylabel)
    if square:
        ax.set_box_aspect(1)
    ax.tick_params(direction="out", width=0.9, length=3)
    for line in ax.spines.values():
        line.set_linewidth(0.9)
    return fig, ax


def roc_curves(curves):
    fig, ax = axes("False-positive rate", "True-positive rate", True)
    for name, group in curves.loc[curves.panel.eq("ROC")].groupby("model", sort=False):
        ax.plot(group.x, group.y, label=name, lw=1.2)
    ax.plot([0, 1], [0, 1], "--", color=".6", lw=0.8)
    ax.legend(frameon=False, fontsize=7)
    return fig


def rate_parity(predictions):
    fig, ax = axes(
        "Observed log$_{10}$ methane rate", "Predicted log$_{10}$ methane rate", True
    )
    for name, frame in predictions.groupby("model", sort=False):
        ax.errorbar(
            frame.observed_log10_rate,
            frame.predicted_log10_rate,
            yerr=frame.prediction_sd,
            fmt="o",
            ms=2.5,
            elinewidth=0.6,
            alpha=0.65,
            label=name,
        )
    bounds = [
        min(ax.get_xlim()[0], ax.get_ylim()[0]),
        max(ax.get_xlim()[1], ax.get_ylim()[1]),
    ]
    ax.plot(bounds, bounds, "--", color=".6", lw=0.8)
    ax.set(xlim=bounds, ylim=bounds)
    ax.legend(frameon=False, fontsize=7)
    return fig


def prioritization(profiles):
    fig, ax = axes("Independent studies", "Methane production support")
    for labelled, group in profiles.groupby(profiles.n_binary_records.gt(0)):
        ax.scatter(
            group.n_studies,
            group["P2_15__study__TabPFN__support_mean"],
            s=12 + 65 * group.consensus_top15_frequency,
            edgecolors=BLUE,
            facecolors=BLUE if labelled else "white",
            linewidths=0.7,
            label="Binary-labelled" if labelled else "Unlabelled",
        )
    ax.legend(frameon=False, fontsize=8)
    return fig


def mechanism_space(reference, candidates):
    fig, ax = axes("UMAP 1", "UMAP 2", True)
    colours = {"A1": "#819cab", "A2": "#a3aaa1", "A3": "#8a88a0", "A4": "#b39b81"}
    for name, points in reference.groupby("archetype_code"):
        colour = colours[name]
        ax.scatter(points.UMAP1_plot, points.UMAP2_plot, s=22, color=colour, label=name)
    medoids = reference[reference.is_medoid.astype(str).str.lower().isin(["true", "1"])]
    ax.scatter(medoids.UMAP1_plot, medoids.UMAP2_plot, marker="D", color=".2", s=24)
    for row in candidates.itertuples():
        chosen = row.condition_id == "YP3-LIGHT-DIRECT"
        ax.scatter(
            row.UMAP1_plot,
            row.UMAP2_plot,
            marker="D" if chosen else "o",
            facecolors=RED if chosen else "none",
            edgecolors=RED if chosen else ".25",
            s=45,
        )
        if chosen:
            ax.annotate(
                "YP3–M. barkeri",
                (row.UMAP1_plot, row.UMAP2_plot),
                xytext=(6, 5),
                textcoords="offset points",
                color=RED,
                fontsize=8,
            )
    ax.legend(frameon=False, fontsize=7)
    return fig


def matrix(frame, digits=2):
    data = frame.set_index(frame.columns[0])
    fig, ax = axes()
    ax.imshow(data, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(
        range(data.shape[1]), data.columns, rotation=45, ha="right", fontsize=7
    )
    ax.set_yticks(range(len(data)), data.index, fontsize=7)
    for (i, j), v in np.ndenumerate(data.to_numpy()):
        ax.text(
            j,
            i,
            f"{v:.{digits}f}",
            ha="center",
            va="center",
            fontsize=7,
            color="white" if v > 0.6 else ".15",
        )
    return fig


def condition_support(frame):
    frame = frame.sort_values("final_priority")
    fig, ax = axes("Support / rank frequency")
    y = np.arange(len(frame))
    p = frame.methane_probability_median
    ax.barh(y + 0.19, frame.prob_top_2, height=0.17, color="#abc0cd", label="Top two")
    ax.barh(y, frame.prob_rank_1, height=0.17, color=BLUE, label="First")
    ax.errorbar(
        p,
        y - 0.19,
        xerr=[p - frame.methane_probability_q025, frame.methane_probability_q975 - p],
        fmt="o",
        color=".2",
        ms=3,
        capsize=2,
        label="Support",
    )
    ax.set_yticks(y, frame.condition_id, fontsize=8)
    ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=7)
    return fig


def voltammogram(frame):
    current = next(k for k in frame if k.startswith("Current_"))
    fig, ax = axes(
        "Potential (V)", "Current (" + current.split("_")[1].replace("u", "µ") + ")"
    )
    for (series, trace), points in frame.groupby(["Series", "Trace"], sort=False):
        points = points.sort_values("Point")
        ax.plot(points.Potential_V, points[current], lw=1, label=f"{series} · {trace}")
    ax.legend(frameon=False, fontsize=7)
    return fig
