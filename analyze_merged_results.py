# %% Imports
import os
import pickle
import warnings

import cmb
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import pyvista as pv
import pyvistaqt as pvqt
import seaborn as sns
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.transforms import Bbox
from pyvista import BasePlotter
from scipy.stats import wilcoxon
from vtkmodules.vtkCommonCore import VTK_FONT_FILE

from config import (
    TEXTWIDTH_IN,
    cmb_dir,
    error_metric,
    excluded_subjects,
    group_plots_dir,
    merged_localization_results_file,
    methods,
    overwrite,
    set_plot_style,
    simulation_cerebellum_subsampling,
    simulation_src_file,
    subject_labels,
)
from config import subject as mesh_subject

# VTK renders through X11, so Qt must use xcb on Wayland too.
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
set_plot_style()

# %% Settings shared by all plots
# Error metrics: key -> (result column, description). config.error_metric picks one.
metrics = {
    "seed": ("dist_from_seed", r"PLE$_\mathrm{seed}$"),
    "patch": ("dist_from_patch", r"PLE$_\mathrm{patch}$"),
}
metric = error_metric
assert metric in metrics, f"Unknown error_metric {metric!r}, use one of {[*metrics]}."
metric_column, metric_description = metrics[metric]
metric_label = f"{metric_description} (mm)"  # no capitalize: it would give "Ple"

src_types = ["full", "dipole"]
# Display names for the source spaces in plots.
src_type_labels = {"full": "full", "dipole": "patch-dipole"}
hue_order = [src_type_labels[src_type] for src_type in src_types]
pal = dict(zip(hue_order, ("#4C72B0", "#DD8452")))

# Differences are always patch-dipole − full: negative (blue) = patch-dipole closer.
diff_name = "patch-dipole − full"
diff_label = f"{diff_name.capitalize()} (mm)"
diff_cmap = "vlag"  # seaborn's blue-white-red diverging map
# Font file of the matplotlib font (set_plot_style), so that the text in the 3D views
# has the same font family as in the other plots (VTK has no font lookup by name).
font_file = font_manager.findfont(
    font_manager.FontProperties(family=plt.rcParams["font.family"])
)

# Errors are plotted on a log scale: they span ~0.01–140 mm, and on a linear scale the
# long sLORETA tail (~5% of patches > 50 mm) would squeeze the bulk of the data.

# The 3D views open blocking pyvista windows; set False for quick or headless runs.
make_3d_plots = True

# PNGs and PDFs go to their own subdirectories.
for extension in ("png", "pdf"):
    (group_plots_dir / extension).mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 110)  # characters per line before wrapping


def save_fig(fig: Figure, name: str, metric_suffix: bool = True) -> None:
    """Save a figure as PNG and PDF to the png and pdf subdirectories of the group
    plots directory.

    The file name gets the error metric as a suffix unless metric_suffix is False
    (figures that do not depend on the metric). Existing files are not overwritten.
    """
    stem = f"{name}_{metric}" if metric_suffix else name
    for extension in ("png", "pdf"):
        fname = group_plots_dir / extension / f"{stem}.{extension}"
        if fname.exists() and not overwrite:
            print(f"Not overwriting existing {fname}")
            continue
        fig.savefig(fname, dpi=300)
        print(f"Saved {fname}")


def save_screenshot(
    plotter: BasePlotter, name: str, metric_suffix: bool = True
) -> None:
    """Save a 3D view as PNG to the png subdirectory of the group plots directory
    unless it already exists.

    The file name gets the error metric as a suffix unless metric_suffix is False.
    """
    stem = f"{name}_{metric}" if metric_suffix else name
    fname = group_plots_dir / "png" / f"{stem}.png"
    if fname.exists() and not overwrite:
        print(f"Not overwriting existing {fname}")
        return
    plotter.screenshot(fname)
    print(f"Saved {fname}")


# %% Load the results of all subjects, leaving out the excluded subjects.
results_df = pd.read_parquet(merged_localization_results_file)
excluded = sorted(set(results_df["subject"]) & set(excluded_subjects))
results_df = results_df[~results_df["subject"].isin(excluded)].copy()
subjects = sorted(results_df["subject"].unique())
subject_tick_labels = [subject_labels[subject] for subject in subjects]
print(f"Excluded subjects: {excluded}")
print(f"{len(subjects)} subjects in the analysis: {subjects}")
print(f"Error metric: {metric_description}")

# %% Prepare data: error in mm, peaks in the cerebellum, fixed category order
results_df["error_mm"] = results_df[metric_column] * 1000
results_df["in_cerebellum"] = results_df["peak_source_space"] == "cerebellum"
results_df["method"] = pd.Categorical(results_df["method"], categories=methods)
results_df["src_type"] = pd.Categorical(results_df["src_type"], categories=src_types)
results_df["src_label"] = results_df["src_type"].cat.rename_categories(src_type_labels)

# %% Prepare data: CMB atlas (flatmap and inflated surface of the dense cerebellum)
with open(cmb_dir / "data" / "cerebellum_geo", "rb") as f:
    cerebellum_geo = pickle.load(f)

n_vertices = len(
    cerebellum_geo["dw_data"][f"{simulation_cerebellum_subsampling}_verts"]
)

# %% Prepare data: statistics per subject
subject_df = (
    results_df.groupby(["method", "subject", "src_type"], observed=True)
    .agg(
        median_mm=("error_mm", "median"),
        mean_mm=("error_mm", "mean"),
        cerebellum_pct=("in_cerebellum", "mean"),
    )
    .reset_index()
)
subject_df["cerebellum_pct"] *= 100  # convert to percent
subject_df["cortex_pct"] = 100 - subject_df["cerebellum_pct"]
subject_df["src_label"] = subject_df["src_type"].cat.rename_categories(src_type_labels)


def get_subject_wide(method: str, value: str) -> pd.DataFrame:
    """Get a wide-format DataFrame of one subject-level value.

    Example
    -------
    >>> wide = get_subject_wide("dSPM", "median_mm")
    >>> print(wide.head())
    src_type        full     dipole
    subject
    sub-s01y1  13.233143  11.044176
    sub-s02y2  12.961390  11.399957
    sub-s03y3  14.804645  12.521134
    sub-s04y4  14.374120  13.160363
    sub-s05y1  13.430944  12.031080
    """
    return subject_df[subject_df["method"] == method].pivot(
        index="subject", columns="src_type", values=value
    )[src_types]


# %% Prepare data: paired per-patch errors (one row per method, subject and patch)
paired_df = results_df.pivot(
    index=["method", "subject", "patch_idx"],
    columns="src_type",
    values="error_mm",
)
paired_df.columns = [f"{src_type}_mm" for src_type in paired_df.columns]
paired_df = paired_df.reset_index()
paired_df["diff_mm"] = paired_df["dipole_mm"] - paired_df["full_mm"]

# %% Prepare data: Wilcoxon signed-rank tests across subjects
# Subjects are the independent units: one median error (or percentage of peaks in
# the cerebellum) per subject and source space.
stats_rows = []
for method in methods:
    for value in ["median_mm", "cerebellum_pct"]:
        wide = get_subject_wide(method, value)
        diff = wide["dipole"] - wide["full"]
        test = wilcoxon(wide["dipole"], wide["full"])
        stats_rows.append(
            {
                "method": method,
                "measure": value,
                "median_full": wide["full"].median(),
                "median_dipole": wide["dipole"].median(),
                "median_diff": diff.median(),
                "n_dipole_lower": int((diff < 0).sum()),
                "n_subjects": len(diff),
                "W": test.statistic,  # pyright: ignore[reportAttributeAccessIssue]
                "p": test.pvalue,  # pyright: ignore[reportAttributeAccessIssue]
            }
        )
stats_df = pd.DataFrame(stats_rows).set_index(["method", "measure"])

# %% Summary tables
print(f"{metric_label}, all subjects and patches:")
print(
    results_df.groupby(["method", "src_type"], observed=True)["error_mm"]
    .describe()
    .round(2)
)

print(f"Per subject: median and mean {metric_description} (mm), % peaks in cerebellum:")
print(
    subject_df.pivot(
        index=["method", "subject"],
        columns="src_type",
        values=["median_mm", "mean_mm", "cerebellum_pct"],
    ).round(1)
)

print(f"Per subject: patch-dipole − full {metric_description} per patch:")
print(
    paired_df.groupby(["method", "subject"], observed=True)["diff_mm"]
    .agg(
        median_diff_mm="median",
        mean_diff_mm="mean",
        dipole_closer_pct=lambda diff: 100 * (diff < 0).mean(),
    )
    .round(2)
)

print("Paired Wilcoxon tests, patch-dipole vs. full, subject-level values:")
print(stats_df.round(4).to_string())

# %% Plot helper: paired subject values (one line per subject, full → patch-dipole)


def plot_paired_subject_values(
    value: str, ylabel: str, name: str, metric_suffix: bool = True
) -> None:
    """Subject values of both source spaces joined by a line per subject, with the
    median over subjects, one panel per method."""
    x = np.arange(len(src_types))
    fig, axes = plt.subplots(
        1, len(methods), figsize=(4.5 * len(methods), 5), sharey=True, squeeze=False
    )
    for ax, method in zip(axes[0], methods):
        wide = get_subject_wide(method, value)
        for _, row in wide.iterrows():
            ax.plot(x, row, color="0.6", marker="o", linewidth=1)
        ax.plot(
            x,
            wide.median(),
            color="black",
            marker="o",
            linewidth=2.5,
            label="median over subjects",
        )
        ax.set_xticks(x, hue_order)
        ax.set_xlim(-0.3, len(src_types) - 0.7)
        ax.set_title(method)
    axes[0, 0].set_ylabel(ylabel)
    axes[0, 0].legend()
    fig.tight_layout()
    save_fig(fig, name, metric_suffix=metric_suffix)
    plt.show()


# %% Plot: subject medians, full vs. patch-dipole
plot_paired_subject_values(
    "median_mm", f"Subject median {metric_description} (mm)", "subject_medians"
)

# %% Plot: error distribution per subject (split violins)
panel_ratio = 0.4
fig, axes = plt.subplots(
    len(methods),
    1,
    figsize=(TEXTWIDTH_IN, TEXTWIDTH_IN * panel_ratio * len(methods)),
    sharex=True,
    sharey=True,
    squeeze=False,
    dpi=300,
    layout="constrained",
)
for ax, method in zip(axes[:, 0], methods):
    # Violins instead of boxes: they show the second mode of the sLORETA errors
    # (~100 mm). Full on the left half, patch-dipole on the right, with quartiles.
    sns.violinplot(
        data=results_df[results_df["method"] == method],
        x="subject",
        y="error_mm",
        order=subjects,
        hue="src_label",
        hue_order=hue_order,
        palette=pal,
        split=True,
        inner="quart",
        cut=0,  # no density beyond the smallest and largest errors
        log_scale=True,  # density estimated in log space
        linewidth=0.8,
        ax=ax,
    )
    ax.set_title(method)
    ax.set_xlabel("")
    ax.set_ylabel(metric_label)
    # One legend, outside the top panel (inside it covers the last subject).
    if ax is axes[0, 0]:
        ax.legend(title=None)
    else:
        ax.get_legend().remove()
axes[-1, 0].set_xticks(np.arange(len(subjects)), subject_tick_labels)
axes[-1, 0].tick_params(axis="x")
save_fig(fig, "subject_distributions")
plt.show()

# %% Plot: paired per-patch errors per subject (one line per patch)
offset = 0.2  # full at subject tick - offset, patch-dipole at + offset
# Symmetric color limit (mm) of the line colors, shared by the methods and metrics.
diff_color_lim = 10
rng = np.random.default_rng(0)

fig, axes = plt.subplots(
    len(methods), 1, figsize=(12, 4 * len(methods)), sharex=True, squeeze=False
)
for ax, method in zip(axes[:, 0], methods):
    method_df = paired_df[paired_df["method"] == method]
    x = method_df["subject"].map({s: i for i, s in enumerate(subjects)}).to_numpy()
    full = method_df["full_mm"].to_numpy()
    dipole = method_df["dipole_mm"].to_numpy()
    # Lines are colored by the patch-dipole − full difference of their end points.
    diff = method_df["diff_mm"].to_numpy()
    x_full = x - offset
    x_dipole = x + offset
    # Random drawing order so that neither the steep nor the flat lines (nor the
    # last subjects in the data) systematically cover the others.
    order = rng.permutation(len(diff))
    segments = np.stack(
        [np.column_stack([x_full, full]), np.column_stack([x_dipole, dipole])],
        axis=1,
    )[order]
    norm = Normalize(-diff_color_lim, diff_color_lim)
    lines = LineCollection(
        segments, cmap=diff_cmap, norm=norm, linewidths=0.2, alpha=0.9
    )
    lines.set_array(diff[order])
    ax.add_collection(lines)
    ax.scatter(
        np.concatenate([x_full, x_dipole]),
        np.concatenate([full, dipole]),
        s=0.5,
        color="0.4",
        linewidths=0,
        zorder=3,
    )
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(subjects)), subject_tick_labels)
    ax.set_title(method)
    ax.set_ylabel(metric_label)
    # Color bar without the line transparency so its colors stay readable; the
    # arrows mark that larger differences are drawn with the end colors.
    fig.colorbar(
        ScalarMappable(norm=norm, cmap=diff_cmap),
        ax=ax,
        label="Difference (mm)",
        extend="both",
    )
axes[-1, 0].tick_params(axis="x", rotation=45)
fig.tight_layout()
save_fig(fig, "subject_paired_patches")
plt.show()

# %% Plot: error and paired difference distributions pooled over subjects
# The differences go up to ~115 mm, with most within ±10 mm: symlog x axis, linear
# within ±diff_linthresh. The bins are log-spaced beyond it and linear inside it, 10 per
# displayed decade, so all bins have the same width on the plot.
diff_linthresh = 1  # mm
max_abs_diff = paired_df["diff_mm"].abs().max()
n_log_edges = int(np.ceil(10 * np.log10(max_abs_diff / diff_linthresh))) + 1
pos_edges = np.logspace(np.log10(diff_linthresh), np.log10(max_abs_diff), n_log_edges)
diff_bin_edges = np.concatenate(
    [
        -pos_edges[::-1],
        np.linspace(-diff_linthresh, diff_linthresh, 21)[1:-1],
        pos_edges,
    ]
)

# Top row: errors of both source spaces, bottom row: their paired differences.
fig, axes = plt.subplots(
    2,
    len(methods),
    figsize=(TEXTWIDTH_IN, TEXTWIDTH_IN),
    sharey="row",
    squeeze=False,
    dpi=300,
    layout="constrained",
)
for ax, method in zip(axes[0], methods):
    method_df = results_df[results_df["method"] == method]
    sns.histplot(
        data=method_df,
        x="error_mm",
        hue="src_label",
        hue_order=hue_order,
        palette=pal,
        bins=60,  # with log_scale, seaborn spaces the bins evenly in log10
        log_scale=True,
        common_norm=False,
        element="step",
        alpha=0.3,
        ax=ax,
    )
    # The source space colors are the same in both panels: one figure legend above
    # them (from the seaborn hue legend) instead of one per panel.
    hue_legend = ax.get_legend()
    hue_handles = list(hue_legend.legend_handles)
    hue_labels = [text.get_text() for text in hue_legend.get_texts()]
    # Median of each source space as a dashed line in its color.
    handles = []
    labels = []
    for src_type in src_types:
        dist = method_df.loc[method_df["src_type"] == src_type, "error_mm"]
        src_label = src_type_labels[src_type]
        handles.append(ax.axvline(dist.median(), color=pal[src_label], linestyle="--"))
        labels.append(f"median {dist.median():.1f} mm")
    ax.legend(handles, labels, loc="upper left", fontsize="small")
    ax.set_title(method)
    ax.set_xlabel(metric_label)
fig.legend(hue_handles, hue_labels, loc="outside upper center", ncols=len(hue_labels))
for ax, method in zip(axes[1], methods):
    diff = paired_df.loc[paired_df["method"] == method, "diff_mm"]
    sns.histplot(x=diff, bins=diff_bin_edges, element="step", color="0.5", ax=ax)
    ax.set_xscale("symlog", linthresh=diff_linthresh)
    ax.xaxis.set_major_formatter("{x:g}")  # -10, -1, 0, ... instead of -10^1, -10^0
    ax.axvline(0, color="black", linewidth=1, label="zero")
    ax.axvline(
        diff.median(),
        color="black",
        linestyle="--",
        label=f"median {diff.median():.1f} mm",
    )
    # Share of patches as a text-only legend entry (no title: the method is in the
    # title of the error histogram above).
    """
    ax.plot(
        [],
        [],
        " ",
        label=f"patch-dipole closer\nin {100 * (diff < 0).mean():.0f}% of patches",
    )
    """
    ax.set_xlabel(diff_label)
    # The legends are next to each other at the gap between the panels: the left one
    # in the upper right corner, the right one shifted left, partly out of the plot
    # box, so that it covers less of the histogram. They are left out of the
    # constrained layout, which would otherwise widen the gap to fit them.
    if ax is axes[1, -1]:
        legend = ax.legend(
            fontsize="small", loc="upper left", bbox_to_anchor=(-0.12, 1)
        )
    else:
        legend = ax.legend(fontsize="small", loc="upper right", bbox_to_anchor=(1, 1))
    legend.set_in_layout(False)
save_fig(fig, "error_distribution")
plt.show()

# %% Plot: errors colored by the source space of the peak (cerebellum or cortex)
# Stacked histograms: the outline is the whole error distribution of the panel, and the
# colors show which part of it comes from patches whose peak is in the cortex.
peak_location_order = ["cerebellum", "cortex"]
peak_location_pal = dict(zip(peak_location_order, ("#55A868", "#C44E52")))
peak_location_df = results_df.assign(
    peak_location=np.where(results_df["in_cerebellum"], "cerebellum", "cortex")
)
# The same 60 log-spaced bins in every panel (with log_scale, binrange is in log10).
error_binrange = tuple(np.log10(results_df["error_mm"].agg(["min", "max"])))
fig, axes = plt.subplots(
    len(src_types),
    len(methods),
    figsize=(TEXTWIDTH_IN, TEXTWIDTH_IN * 0.8),
    sharex=True,
    sharey=True,
    squeeze=False,
    dpi=300,
    layout="constrained",
)
for row, src_type in zip(axes, src_types):
    for ax, method in zip(row, methods):
        panel_df = peak_location_df[
            (peak_location_df["method"] == method)
            & (peak_location_df["src_type"] == src_type)
        ]
        sns.histplot(
            data=panel_df,
            x="error_mm",
            hue="peak_location",
            hue_order=peak_location_order,
            palette=peak_location_pal,
            bins=60,
            binrange=error_binrange,
            log_scale=True,
            multiple="stack",
            element="step",
            legend=False,
            ax=ax,
        )
        cortex_pct = 100 * (panel_df["peak_location"] == "cortex").mean()
        ax.set_title(
            f"{method}, {src_type_labels[src_type]}\n({cortex_pct:.0f}% of peaks in cortex)"
        )
        ax.set_xlabel(metric_label)
fig.legend(
    [
        plt.Rectangle((0, 0), 1, 1, color=peak_location_pal[loc])
        for loc in peak_location_order
    ],
    [f"peak in {loc}" for loc in peak_location_order],
    loc="outside upper center",
    ncols=len(peak_location_order),
)
save_fig(fig, "error_by_peak_location")
plt.show()

# %% Plot: paired per-patch differences per subject
fig, axes = plt.subplots(
    len(methods), 1, figsize=(9, 3.5 * len(methods)), sharex=True, squeeze=False
)
for ax, method in zip(axes[:, 0], methods):
    sns.boxplot(
        data=paired_df[paired_df["method"] == method],
        x="subject",
        y="diff_mm",
        order=subjects,
        color="0.5",  # neutral, as in the difference histograms
        showfliers=False,
        ax=ax,
    )
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title(f"{method} (negative = patch-dipole closer, outliers not shown)")
    ax.set_xlabel("")
    ax.set_ylabel(diff_label)
axes[-1, 0].set_xticks(np.arange(len(subjects)), subject_tick_labels)
axes[-1, 0].tick_params(axis="x", rotation=45)
fig.suptitle(metric_label)
fig.tight_layout()
save_fig(fig, "paired_difference_by_subject")
plt.show()

# %% Plot: peaks in the cortex per subject (does not depend on the metric)
plot_paired_subject_values(
    "cortex_pct", "Peaks in cortex (%)", "cortex_peaks", metric_suffix=False
)

# %% Plot: across-subject median on the cerebellar flatmap
# The subject meshes share the vertex numbering of the dense atlas mesh. Each
# subject's patch values are spread to the vertices of the patches (mean where
# patches overlap, NaN where there is no patch), then the median over subjects is
# taken for each vertex.
# Linear color scales (mm) of the errors and the differences, shared by the methods
# and the 3D views; fixed so that the seed and patch figures can be compared. The
# errors are clipped at 30 mm (sLORETA hotspots reach ~89 mm) and the differences at
# ±10 mm (they span ~−14 to +36 mm for both metrics); the color bars show the
# clipping. The ticks are the values labeled on the color bars.
error_norm = Normalize(0, 30)
error_ticks = (0, 5, 10, 15, 20, 25, 30)
diff_norm = Normalize(-10, 10)
diff_ticks = (-10, -5, 0, 5, 10)
# Columns of the figure (and of the 3D views): data name -> panel label.
panel_labels = {
    "full": src_type_labels["full"],
    "dipole": src_type_labels["dipole"],
    "diff": diff_name,
}
# Vertices of every subject's patches (the Poisson patches differ between subjects).
patch_vertices = results_df.drop_duplicates(["subject", "patch_idx"]).set_index(
    ["subject", "patch_idx"]
)["patch_vertices"]


def patch_values_to_flatmap_data(values: pd.Series, reduce=np.nanmedian) -> np.ndarray:
    """Median (or another reduce over axis 0) over subjects of per-patch values
    (indexed by subject and patch_idx)."""
    subject_data = []
    for subject, subject_values in values.groupby(level="subject"):
        value_sum = np.zeros(n_vertices)
        n_patches = np.zeros(n_vertices)
        for (_, patch_idx), value in subject_values.items():
            vertices = patch_vertices[(subject, patch_idx)]
            value_sum[vertices] += value
            n_patches[vertices] += 1
        with np.errstate(invalid="ignore"):  # 0 / 0 = NaN where there is no patch
            subject_data.append(value_sum / n_patches)
    with warnings.catch_warnings():  # vertices without a patch in any subject
        warnings.simplefilter("ignore", RuntimeWarning)
        return reduce(subject_data, axis=0)


def get_color_map(name: str) -> tuple[str, Normalize, tuple[float, ...], str]:
    """Color map, norm, color bar ticks and color bar extend (the clipped ends, as in
    matplotlib) of a column: the errors share one, the differences have their own."""
    if name == "diff":
        return diff_cmap, diff_norm, diff_ticks, "both"
    return "viridis", error_norm, error_ticks, "max"


def draw_flatmap(ax: Axes, data: np.ndarray, cmap: str, norm: Normalize) -> None:
    """Draw per-vertex data of the dense cerebellum on the flatmap in ax.

    Same drawing as cmb.visualization.plot_flatmap, which always makes its own figure.
    Uses private cmb functions, so this may break with a new cmb version.
    """
    for outline in cerebellum_geo["flatmap_outlines"]:
        # Minus x plots the left hemisphere on the left, as in cmb.
        ax.plot(-outline[:, 0], outline[:, 1], linestyle="--", linewidth=0.4, c="k")
    for region_key in cerebellum_geo["flatmap_inds"]:
        triangulation, region_vertices = (
            cmb.visualization._build_flatmap_region_triangulation(
                cerebellum_geo, region_key, simulation_cerebellum_subsampling
            )
        )
        ax.tripcolor(
            triangulation,
            data[region_vertices],
            cmap=cmap,
            norm=norm,
            shading="gouraud",
            rasterized=True,  # vector triangles would make the PDF ~12 MB
        )
    cmb.visualization._draw_anatomical_annotations(ax)
    ax.set_aspect("equal")
    ax.axis("off")


# Per-vertex data of the full and patch-dipole errors and of their difference,
# reused by the 3D views.
patch_values = paired_df.set_index(["method", "subject", "patch_idx"])
columns = {"full": "full_mm", "dipole": "dipole_mm", "diff": "diff_mm"}
flatmap_data = {
    (method, name): patch_values_to_flatmap_data(patch_values.loc[method, column])
    for method in methods
    for name, column in columns.items()
}


def axes_content_bbox(ax: Axes):
    """Bbox (display coordinates) of an axes and its texts, for placing a row title
    left of the flatmap annotations. The texts present now are used, so call this
    before adding the title itself."""
    texts = list(ax.texts)

    def get_bbox(renderer) -> Bbox:
        return Bbox.union(
            [ax.get_window_extent(renderer)]
            + [text.get_window_extent(renderer) for text in texts]
        )

    return get_bbox


# Rows: methods, columns: full, patch-dipole, difference.
fig, axes = plt.subplots(
    len(methods),
    len(panel_labels),
    figsize=(4.5 * len(panel_labels), 5.5 * len(methods)),
    squeeze=False,
    layout="constrained",
)
for row, method in enumerate(methods):
    for col, (name, label) in enumerate(panel_labels.items()):
        cmap, norm, _, _ = get_color_map(name)
        ax = axes[row, col]
        draw_flatmap(ax, flatmap_data[(method, name)], cmap, norm)
        # Source spaces as column titles (top row) and methods as row titles (left).
        if row == 0:
            ax.set_title(label, fontsize="x-large")
        if col == 0:
            ax.annotate(
                method,
                xy=(0, 0.5),
                # Left of the anatomical labels, which are drawn left of the flatmap.
                xycoords=axes_content_bbox(ax),
                xytext=(-10, 0),
                textcoords="offset points",
                rotation=90,
                ha="right",
                va="center",
                fontsize="x-large",
            )
# The difference is the median over subjects of the per-patch paired differences
# spread to the vertices (unlike the difference of means in the cortex peak plot).
for name, colorbar_axes, colorbar_label in [
    ("error", axes[:, :2], metric_label),
    ("diff", axes[:, 2], "Difference (mm)"),
]:
    cmap, norm, ticks, extend = get_color_map(name)
    fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap),
        ax=colorbar_axes,
        label=colorbar_label,
        shrink=0.6,
        extend=extend,  # arrow at the top when the values are clipped
        ticks=ticks,
        format="{x:g}",
    )
fig.suptitle(f"{metric_label}, median over {len(subjects)} subjects")
save_fig(fig, "group_flatmap")
plt.show()

# %% Plot: across-subject median in 3D, inflated atlas and one subject's folded mesh
# The same per-vertex data as the flatmap. The folded mesh is the dense cerebellar
# source space of the config subject, which has the vertex numbering of the atlas.


def plot_group_3d(
    verts: np.ndarray,
    tris: np.ndarray,
    window_title: str,
    data: dict[tuple[str, str], np.ndarray],
    color_maps: dict[str, tuple[str, Normalize, tuple[float, ...], str]],
    bar_titles: tuple[str, str],
    views: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]],
) -> pvqt.BackgroundPlotter:
    """Grouped 3D view: rows views × methods, columns full, dipole, difference.

    data holds the per-vertex values by (method, column name) and color_maps the color
    map, norm, color bar ticks and extend by column name ("full", "dipole", "diff"), as
    returned by get_color_map. bar_titles are the titles of the full/dipole and the
    difference color bars. views maps a view name to the camera direction (from the
    mesh center) and up vector of that view. The rows are method-major (all views of
    the first method, then all views of the next), and each view has its own camera.

    The panels show the normed data (0–1, values beyond the limits get the end colors)
    and the color bars label the ticks with their data values, so any matplotlib norm
    works. VTK color bars have no extension arrows, so the end ticks of clipped ends
    (extend "max", "min" or "both") are labeled "≥ <limit>" / "≤ <limit>".

    As in the flatmap, the source spaces are column titles and the methods row
    titles, one per method centered on the rows of its views.
    """
    # First grid row of each method: the grid row 0 has the column titles, and an
    # empty, low spacer row separates the methods.
    method_rows = {method: 1 + i * (len(views) + 1) for i, method in enumerate(methods)}
    # Grid row -> (view, method) of the mesh rows.
    rows = {
        first_row + i: (view, method)
        for method, first_row in method_rows.items()
        for i, view in enumerate(views)
    }
    n_grid_rows = max(rows) + 1
    spacer_weight = 0.1
    # Rows: column titles, then one per method and view (with the spacer rows between
    # the methods). Columns: row titles, full, patch-dipole, their color bar,
    # difference, its color bar. The titles have their own row and column so that they
    # don't cover the meshes. The window is about as high as the wide meshes need (VTK
    # fits a mesh to the panel height, so the zoom below makes the meshes fill the
    # panel width).
    panel_cols = {"full": 1, "dipole": 2, "diff": 4}
    plotter = pvqt.BackgroundPlotter(
        shape=(n_grid_rows, 6),
        row_weights=[0.15]
        + [1 if row in rows else spacer_weight for row in range(1, n_grid_rows)],
        # The last column is wider for its longer color bar title.
        col_weights=[0.1, 1, 1, 0.6, 1, 0.85],
        # Color bar columns span all mesh rows, and each row title spans the rows of
        # its method.
        groups=[(np.s_[1:], 3), (np.s_[1:], 5)]
        + [
            (np.s_[first_row : first_row + len(views)], 0)
            for first_row in method_rows.values()
        ],
        window_size=(
            2050,
            round(60 + 270 * (len(rows) + spacer_weight * (len(methods) - 1))),
        ),
        border=False,
        title=window_title,
    )
    plotter.set_background("white")
    # Column titles (pyvista has no subplot titles).
    for name, col in panel_cols.items():
        plotter.subplot(0, col)
        col_title = plotter.add_text(
            panel_labels[name],
            position=(0.5, 0.5),
            viewport=True,
            font_size=24,
            color="black",
            font_file=font_file,
        )
        col_title.prop.justification_horizontal = "center"
        col_title.prop.justification_vertical = "center"
    for method, first_row in method_rows.items():
        plotter.subplot(first_row, 0)
        row_title = plotter.add_text(
            method,
            position=(0.5, 0.5),
            viewport=True,
            font_size=24,
            color="black",
            font_file=font_file,
        )
        row_title.prop.orientation = 90
        row_title.prop.justification_horizontal = "center"
        row_title.prop.justification_vertical = "center"
    actors = {}
    for row, (_, method) in rows.items():
        for name, col in panel_cols.items():
            cmap, norm, ticks, extend = color_maps[name]
            # Proper minus sign (U+2212) in the negative ticks, as in matplotlib.
            tick_labels = [f"{tick:g}".replace("-", "\u2212") for tick in ticks]
            if extend in ("max", "both"):
                tick_labels[-1] = f"\u2265 {tick_labels[-1]}"
            if extend in ("min", "both"):
                tick_labels[0] = f"\u2264 {tick_labels[0]}"
            plotter.subplot(row, col)
            mesh = pv.PolyData.from_regular_faces(verts, tris)
            # NaN (no patch) stays NaN; norm masks it.
            mesh.point_data["value"] = np.ma.filled(norm(data[(method, name)]), np.nan)
            actors[name] = plotter.add_mesh(
                mesh,
                scalars="value",
                cmap=cmap,
                clim=(0, 1),
                show_scalar_bar=False,
                annotations={
                    float(norm(tick)): label for tick, label in zip(ticks, tick_labels)
                },
            )
    # Color bars in their own columns (one for the errors, one for the differences).
    # Short titles because the color bar columns are narrow (metric in the window
    # title). They must differ: pyvista shares the color map of bars with one title.
    for name, col, title in [("full", 3, bar_titles[0]), ("diff", 5, bar_titles[1])]:
        plotter.subplot(1, col)
        scalar_bar = plotter.add_scalar_bar(
            title=title,
            mapper=actors[name].mapper,
            n_labels=0,  # the ticks are annotations with the data values
            color="black",
            vertical=True,
            position_x=0.4,  # room for the "≤ −10" style tick labels
            position_y=0.2,
            height=0.6,
            width=0.15,
            # Fixed sizes: VTK would otherwise shrink the text to fit the bar. Almost
            # as large as the row/column titles (add_text doubles their font_size 24).
            title_font_size=44,
            label_font_size=40,  # also the tick annotations
            unconstrained_font_size=True,
        )
        # The tick labels are annotations, which have their own text property.
        for text_prop in (
            scalar_bar.GetTitleTextProperty(),
            scalar_bar.GetLabelTextProperty(),
            scalar_bar.GetAnnotationTextProperty(),
        ):
            text_prop.SetFontFamily(VTK_FONT_FILE)
            text_prop.SetFontFile(font_file)
    # One camera per view, set on the view's first panel; link_views gives it to all
    # panels of that view's rows (they show the same surface from the same side), so
    # rotating/zooming a panel moves only the panels of the same view.
    center = np.array(pv.PolyData(verts).center)
    for view, (view_direction, view_up) in views.items():
        view_rows = [row for row, (v, _) in rows.items() if v == view]
        plotter.subplot(view_rows[0], panel_cols["full"])
        plotter.camera.focal_point = center
        plotter.camera.position = center + view_direction
        plotter.camera.up = view_up
        plotter.reset_camera()
        plotter.camera.zoom(1.9)  # fill the panel width (more would cut the sides)
        plotter.link_views(
            [
                plotter.renderers.loc_to_index((row, col))
                for row in view_rows
                for col in panel_cols.values()
            ]
        )
    plotter.render()  # make the Qt render window up to date for the screenshot
    return plotter


# Surfaces of the 3D views, also used by the cortex peak views below: vertices,
# triangles, label, and the camera direction (from the mesh center) and up vector of
# a posterior and an anterior view. The folded mesh is in the MRI frame, viewed from
# -y (posterior) or +y (anterior) with z up, as in cmb.visualization.plot_normal. The
# inflated atlas mesh is rotated relative to it (x flipped, y and z swapped), so the
# same views are from -z and +z with y up.
cb_src = mne.read_source_spaces(simulation_src_file)[1]
dense_idx = cerebellum_geo["dw_data"][simulation_cerebellum_subsampling]
surfaces = {
    "inflated": (
        cerebellum_geo["verts_inflated_fs"][dense_idx],
        cerebellum_geo["dw_data"][f"{simulation_cerebellum_subsampling}_tris"],
        "inflated atlas",
        {"posterior": ((0, 0, -1), (0, 1, 0)), "anterior": ((0, 0, 1), (0, 1, 0))},
    ),
    "folded": (
        cb_src["rr"],
        cb_src["tris"],
        f"{mesh_subject} mesh",
        {"posterior": ((0, -1, 0), (0, 0, 1)), "anterior": ((0, 1, 0), (0, 0, 1))},
    ),
}
group_plotters = []  # keep references so the windows stay open
if make_3d_plots:
    for surface, surface_info in surfaces.items():
        verts, tris, surface_label, views = surface_info
        plotter = plot_group_3d(
            verts,
            tris,
            window_title=f"{metric_label}, median over {len(subjects)} subjects, "
            f"{surface_label}",
            data=flatmap_data,
            color_maps={name: get_color_map(name) for name in panel_labels},
            bar_titles=("Error (mm)", "Difference (mm)"),
            views=views,
        )
        save_screenshot(plotter, f"group_{surface}")
        group_plotters.append(plotter)

# %% Plot: where in the cerebellum the peak goes to the cortex (flatmap)
# Same per-vertex spreading as the error flatmap, with 1 for a patch whose peak is in
# the cortex and 0 otherwise: per subject, the fraction of the patches covering a
# vertex. Across subjects the mean, since the median of so few fractions is coarse.
# Does not depend on the error metric.
in_cortex = results_df.assign(in_cortex=(~results_df["in_cerebellum"]).astype(float))
in_cortex = in_cortex.set_index(["method", "src_type", "subject", "patch_idx"])[
    "in_cortex"
].sort_index()
cortex_data = {}
for method in methods:
    for src_type in src_types:
        cortex_data[(method, src_type)] = patch_values_to_flatmap_data(
            in_cortex.loc[(method, src_type)], reduce=np.nanmean
        )
    cortex_data[(method, "diff")] = (
        cortex_data[(method, "dipole")] - cortex_data[(method, "full")]
    )
cortex_label = "Fraction of peaks in cortex"
# Color map, norm, color bar ticks and extend of each column, as in get_color_map.
fraction_ticks = (0, 0.25, 0.5, 0.75, 1)
cortex_color_maps = {
    "full": ("rocket_r", Normalize(0, 1), fraction_ticks, "neither"),
    "dipole": ("rocket_r", Normalize(0, 1), fraction_ticks, "neither"),
    # The differences span ~−0.14 to +0.94: clipped at ±0.5 for contrast in the
    # typical 0.1–0.3 increases, which only clips a few anterior-lobe spots at the top.
    "diff": (diff_cmap, Normalize(-0.5, 0.5), (-0.5, -0.25, 0, 0.25, 0.5), "max"),
}

fig, axes = plt.subplots(
    len(methods),
    len(panel_labels),
    figsize=(4.5 * len(panel_labels), 5.5 * len(methods)),
    squeeze=False,
    layout="constrained",
)
for row, method in enumerate(methods):
    for col, (name, label) in enumerate(panel_labels.items()):
        cmap, norm, _, _ = cortex_color_maps[name]
        ax = axes[row, col]
        draw_flatmap(ax, cortex_data[(method, name)], cmap, norm)
        ax.set_title(f"{method}, {label}")
for name, colorbar_axes, colorbar_label in [
    ("full", axes[:, :2], cortex_label),
    # Difference of the across-subject means (unlike the median of paired differences
    # in the error flatmap).
    ("diff", axes[:, 2], "Difference"),
]:
    cmap, norm, ticks, extend = cortex_color_maps[name]
    fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap),
        ax=colorbar_axes,
        extend=extend,  # arrow at the top when the values are clipped
        ticks=ticks,
        label=colorbar_label,
        shrink=0.6,
    )
fig.suptitle(f"{cortex_label}, mean over {len(subjects)} subjects")
save_fig(fig, "cortex_peaks_flatmap", metric_suffix=False)
plt.show()

# %% Plot: where the peak goes to the cortex in 3D, inflated atlas and folded mesh
if make_3d_plots:
    for surface, surface_info in surfaces.items():
        verts, tris, surface_label, views = surface_info
        plotter = plot_group_3d(
            verts,
            tris,
            window_title=f"{cortex_label}, mean over {len(subjects)} subjects, "
            f"{surface_label}",
            data=cortex_data,
            color_maps=cortex_color_maps,
            bar_titles=("Cortex frac.", "Difference"),
            views=views,
        )
        save_screenshot(plotter, f"cortex_peaks_{surface}", metric_suffix=False)
        group_plotters.append(plotter)

# %%
