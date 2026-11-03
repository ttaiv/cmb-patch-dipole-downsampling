# %% Imports
import os
import pickle
import warnings

import cmb
import matplotlib
import mne
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from config import (
    cmb_dir,
    error_metric,
    excluded_subjects,
    group_plots_dir,
    merged_localization_results_file,
    methods,
    overwrite,
    simulation_cerebellum_subsampling,
    simulation_src_file,
)
from config import subject as mesh_subject

# Interactive windows unless a backend is set (e.g. MPLBACKEND=Agg for headless runs).
if "MPLBACKEND" not in os.environ:
    matplotlib.use("qtagg")

import matplotlib.pyplot as plt
import pyvista as pv
import pyvistaqt as pvqt
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from pyvista import BasePlotter

# VTK renders through X11, so Qt must use xcb on Wayland too.
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

# %% Settings shared by all plots
# Error metrics: key -> (result column, description). config.error_metric picks one.
metrics = {
    "seed": ("dist_from_seed", "distance from patch seed"),
    "patch": ("dist_from_patch", "distance from nearest patch vertex"),
}
metric = error_metric
assert metric in metrics, f"Unknown error_metric {metric!r}, use one of {[*metrics]}."
metric_column, metric_description = metrics[metric]
metric_label = f"{metric_description.capitalize()} (mm)"

src_types = ["full", "dipole"]
# Display names for the source spaces in plots.
src_type_labels = {"full": "full", "dipole": "patch-dipole"}
hue_order = [src_type_labels[src_type] for src_type in src_types]
pal = dict(zip(hue_order, ("#4C72B0", "#DD8452")))

# Differences are always patch-dipole − full: negative (blue) = patch-dipole closer.
diff_name = "patch-dipole − full"
diff_label = f"{diff_name.capitalize()} (mm)"
diff_cmap = "vlag"  # seaborn's blue-white-red diverging map

# Errors above this (mm) are not shown in the error histograms and the point cloud;
# the long sLORETA tail (~5% of patches > 50 mm) would squeeze the bulk of the data.
max_error_mm = 40

# The 3D views open blocking pyvista windows; set False for quick or headless runs.
make_3d_plots = True

# PNGs and PDFs go to their own subdirectories.
for extension in ("png", "pdf"):
    (group_plots_dir / extension).mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 110)  # characters per line before wrapping
sns.set_theme(style="whitegrid")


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
        fig.savefig(fname, dpi=300, bbox_inches="tight")
        print(f"Saved {fname}")


def save_screenshot(plotter: BasePlotter, name: str) -> None:
    """Save a 3D view as PNG to the png subdirectory of the group plots directory
    unless it already exists."""
    fname = group_plots_dir / "png" / f"{name}_{metric}.png"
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
print(f"Excluded subjects: {excluded}")
print(f"{len(subjects)} subjects in the analysis: {subjects}")
print(f"Error metric: {metric_description}")

# %% Prepare data: error in mm, peaks in the cerebellum, fixed category order
results_df["error_mm"] = results_df[metric_column] * 1000
results_df["in_cerebellum"] = results_df["peak_source_space"] == "cerebellum"
results_df["method"] = pd.Categorical(results_df["method"], categories=methods)
results_df["src_type"] = pd.Categorical(results_df["src_type"], categories=src_types)
results_df["src_label"] = results_df["src_type"].cat.rename_categories(src_type_labels)

# %% Prepare data: lobule of each patch from the CMB atlas
with open(cmb_dir / "data" / "cerebellum_geo", "rb") as f:
    cerebellum_geo = pickle.load(f)

n_vertices = len(
    cerebellum_geo["dw_data"][f"{simulation_cerebellum_subsampling}_verts"]
)
cmb_labels = cerebellum_geo["dw_data"][f"labels {simulation_cerebellum_subsampling}"]
# Lobules of the CMB patches in patch order: label name without the patch number,
# e.g. "lh crus I" for "lh crus I-12".
cmb_lobules = pd.Series([label.name for label in cmb_labels]).str.replace(
    r"-\d+$", "", regex=True
)
# The subject meshes share the vertex numbering of the atlas, so the CMB patch
# containing the seed vertex of a simulated patch gives its lobule.
vertex_lobule = np.empty(n_vertices, dtype=object)
for label, lobule in zip(cmb_labels, cmb_lobules):
    vertex_lobule[label.vertices] = lobule
results_df["lobule"] = vertex_lobule[results_df["seed_vertex"]]
assert results_df["lobule"].notna().all(), "Patch seed outside the CMB patches."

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
    index=["method", "subject", "patch_idx", "lobule"],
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
    median over subjects and the Wilcoxon p-value, one panel per method."""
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
        p = stats_df.loc[(method, value), "p"]
        ax.set_title(f"{method}\nWilcoxon p = {p:.3g} (n = {len(wide)})")
    axes[0, 0].set_ylabel(ylabel)
    axes[0, 0].legend()
    fig.tight_layout()
    save_fig(fig, name, metric_suffix=metric_suffix)
    plt.show()


# %% Plot: subject medians, full vs. patch-dipole
plot_paired_subject_values(
    "median_mm", f"Subject median {metric_description} (mm)", "subject_medians"
)

# %% Plot: error distribution per subject (paired boxes)
fig, axes = plt.subplots(
    len(methods), 1, figsize=(9, 3.5 * len(methods)), sharex=True, squeeze=False
)
for ax, method in zip(axes[:, 0], methods):
    sns.boxplot(
        data=results_df[results_df["method"] == method],
        x="subject",
        y="error_mm",
        order=subjects,
        hue="src_label",
        hue_order=hue_order,
        palette=pal,
        showfliers=False,  # long tails up to ~140 mm would squeeze the boxes
        ax=ax,
    )
    ax.set_title(f"{method} (outliers not shown)")
    ax.set_xlabel("")
    ax.set_ylabel(metric_label)
    # One legend, outside the top panel (inside it covers the last subject).
    if ax is axes[0, 0]:
        ax.legend(title=None, loc="upper left", bbox_to_anchor=(1.01, 1))
    else:
        ax.get_legend().remove()
axes[-1, 0].tick_params(axis="x", rotation=45)
fig.tight_layout()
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
    ax.set_ylim(0, max_error_mm)
    ax.set_xticks(np.arange(len(subjects)), subjects)
    ax.set_title(
        f"{method} ({(full > max_error_mm).sum()} full and "
        f"{(dipole > max_error_mm).sum()} patch-dipole patches > {max_error_mm} mm "
        "not shown)"
    )
    ax.set_ylabel(metric_label)
    # Color bar without the line transparency so its colors stay readable; the
    # arrows mark that larger differences are drawn with the end colors.
    fig.colorbar(
        ScalarMappable(norm=norm, cmap=diff_cmap),
        ax=ax,
        label=diff_label,
        extend="both",
    )
axes[-1, 0].tick_params(axis="x", rotation=45)
fig.tight_layout()
save_fig(fig, "subject_paired_patches")
plt.show()

# %% Plot: error and paired difference distributions pooled over subjects
bin_edges = np.arange(0, max_error_mm + 1, 1.0)
max_diff_mm = 30  # a few patches differ by > 100 mm
diff_bin_edges = np.arange(-max_diff_mm, max_diff_mm + 1, 1.0)

# Top row: errors of both source spaces, bottom row: their paired differences.
fig, axes = plt.subplots(
    2, len(methods), figsize=(6.5 * len(methods), 11), sharey="row", squeeze=False
)
for ax, method in zip(axes[0], methods):
    method_df = results_df[results_df["method"] == method]
    sns.histplot(
        data=method_df[method_df["error_mm"] <= max_error_mm],
        x="error_mm",
        hue="src_label",
        hue_order=hue_order,
        palette=pal,
        bins=bin_edges,
        common_norm=False,
        element="step",
        alpha=0.3,
        ax=ax,
    )
    ax.get_legend().set_title(None)
    # Summary statistics of each source space in the title.
    stats_lines = []
    for src_type in src_types:
        dist = method_df.loc[method_df["src_type"] == src_type, "error_mm"]
        stats_lines.append(
            f"{src_type_labels[src_type]}: median {dist.median():.1f} mm, "
            f"{(dist > max_error_mm).sum()} patches > {max_error_mm} mm not shown"
        )
    ax.set_title("\n".join([f"{method} ({len(subjects)} subjects)", *stats_lines]))
    ax.set_xlabel(metric_label)
for ax, method in zip(axes[1], methods):
    diff = paired_df.loc[paired_df["method"] == method, "diff_mm"]
    shown = diff.abs() <= max_diff_mm
    sns.histplot(x=diff[shown], bins=diff_bin_edges, element="step", color="0.5", ax=ax)
    ax.axvline(0, color="black", linewidth=1)
    ax.axvline(
        diff.median(),
        color="black",
        linestyle="--",
        label=f"median {diff.median():.1f} mm",
    )
    ax.set_title(
        "\n".join(
            [
                f"{method}: {diff_name}",
                f"patch-dipole closer in {100 * (diff < 0).mean():.0f}% of patches",
                (
                    f"{(~shown).sum()} patches with |difference| > {max_diff_mm} "
                    "mm not shown"
                ),
            ]
        )
    )
    ax.set_xlabel(f"{diff_name.capitalize()}, {metric_description} (mm)")
    ax.legend()
fig.tight_layout()
save_fig(fig, "error_distribution")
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
axes[-1, 0].tick_params(axis="x", rotation=45)
fig.suptitle(metric_label)
fig.tight_layout()
save_fig(fig, "paired_difference_by_subject")
plt.show()

# %% Plot: peaks in the cerebellum per subject (does not depend on the metric)
plot_paired_subject_values(
    "cerebellum_pct", "Peaks in cerebellum (%)", "cerebellum_peaks", metric_suffix=False
)

# %% Plot: median per-patch difference by lobule, pooled over subjects
# Patches of every subject (the Poisson patches differ between subjects).
patches_df = results_df.drop_duplicates(["subject", "patch_idx"])
# Mean number of patches per subject in each lobule.
patches_per_lobule = patches_df["lobule"].value_counts() / len(subjects)
# Lobules in CMB patch order.
lobule_order = [
    lobule for lobule in cmb_lobules.unique() if lobule in patches_per_lobule.index
]
assert len(lobule_order) == len(patches_per_lobule), "Unknown lobule in results."

# Ends of the shared difference color map: blue = patch-dipole closer, red = full.
diff_cmap_obj = matplotlib.colormaps[diff_cmap]
dipole_closer_color, full_closer_color = diff_cmap_obj(0.0), diff_cmap_obj(1.0)

y = np.arange(len(lobule_order))
fig, axes = plt.subplots(
    1, len(methods), figsize=(5 * len(methods), 9), sharey=True, squeeze=False
)
for ax, method in zip(axes[0], methods):
    lobule_diff = (
        paired_df[paired_df["method"] == method]
        .groupby("lobule")["diff_mm"]
        .median()
        .reindex(lobule_order)
    )
    colors = [
        dipole_closer_color if diff < 0 else full_closer_color for diff in lobule_diff
    ]
    ax.barh(y, lobule_diff, color=colors)
    ax.axvline(0, color="black", linewidth=1)
    # Leave room on both sides of zero so the zero line shows.
    ax.use_sticky_edges = False
    ax.margins(x=0.05)
    ax.set_title(method)
    ax.set_xlabel(f"Median {diff_name} (mm)")
axes[0, 0].set_yticks(
    y, [f"{lobule} ({patches_per_lobule[lobule]:.0f})" for lobule in lobule_order]
)
axes[0, 0].invert_yaxis()
fig.suptitle(metric_label)
fig.tight_layout()
save_fig(fig, "lobule_difference")
plt.show()

# %% Plot: across-subject median on the cerebellar flatmap
# The subject meshes share the vertex numbering of the dense atlas mesh. Each
# subject's patch values are spread to the vertices of the patches (mean where
# patches overlap, NaN where there is no patch), then the median over subjects is
# taken for each vertex.
error_clim = (0, 30)  # mm; a few outliers reach ~140 mm and would wash out the colors
# Symmetric color limit (mm) of the differences, shared by the methods (and the 3D
# views); fixed so the seed and patch figures can be compared.
diff_lim = 5
# Columns of the figure (and of the 3D views): data name -> panel label.
panel_labels = {
    "full": src_type_labels["full"],
    "dipole": src_type_labels["dipole"],
    "diff": diff_name,
}
patch_vertices = patches_df.set_index(["subject", "patch_idx"])["patch_vertices"]


def patch_values_to_flatmap_data(values: pd.Series) -> np.ndarray:
    """Median over subjects of per-patch values (indexed by subject and patch_idx)."""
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
        return np.nanmedian(subject_data, axis=0)


def get_color_map(name: str, diff_lim: float) -> tuple[str, tuple[float, float]]:
    """Color map and limits of a column: the errors share one, the differences have
    their own (symmetric, ±diff_lim)."""
    if name == "diff":
        return diff_cmap, (-diff_lim, diff_lim)
    return "viridis", error_clim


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
        cmap, clim = get_color_map(name, diff_lim)
        ax = axes[row, col]
        draw_flatmap(ax, flatmap_data[(method, name)], cmap, Normalize(*clim))
        ax.set_title(f"{method}, {label}")
for name, colorbar_axes, colorbar_label in [
    ("error", axes[:, :2], metric_label),
    ("diff", axes[:, 2], diff_label),
]:
    cmap, clim = get_color_map(name, diff_lim)
    fig.colorbar(
        ScalarMappable(norm=Normalize(*clim), cmap=cmap),
        ax=colorbar_axes,
        label=colorbar_label,
        shrink=0.6,
    )
fig.suptitle(f"{metric_label}, median over {len(subjects)} subjects")
save_fig(fig, "group_flatmap")
plt.show()

# %% Plot: across-subject median in 3D, inflated atlas and one subject's folded mesh
# The same per-vertex data as the flatmap. The folded mesh is the dense cerebellar
# source space of the config subject, which has the vertex numbering of the atlas.


def plot_group_3d(
    verts: np.ndarray, tris: np.ndarray, window_title: str
) -> pvqt.BackgroundPlotter:
    """Grouped 3D view: rows methods, columns full, dipole, difference."""
    # Columns: full, patch-dipole, their color bar, difference, its color bar.
    panel_cols = {"full": 0, "dipole": 1, "diff": 3}
    plotter = pvqt.BackgroundPlotter(
        shape=(len(methods), 5),
        col_weights=[1, 1, 0.25, 1, 0.25],
        groups=[(np.s_[:], 2), (np.s_[:], 4)],  # color bar columns span all rows
        window_size=(1800, 900),
        border=False,
        title=window_title,
    )
    plotter.set_background("white")
    actors = {}
    for row, method in enumerate(methods):
        for name, col in panel_cols.items():
            cmap, clim = get_color_map(name, diff_lim)
            plotter.subplot(row, col)
            mesh = pv.PolyData.from_regular_faces(verts, tris)
            mesh.point_data["value_mm"] = flatmap_data[(method, name)]
            actors[name] = plotter.add_mesh(
                mesh, scalars="value_mm", cmap=cmap, clim=clim, show_scalar_bar=False
            )
            # Text at a fixed position and size (corner positions scale the font).
            plotter.add_text(
                f"{method}, {panel_labels[name]}",
                position=(0.03, 0.9),
                viewport=True,
                font_size=12,
                color="black",
            )
    # Color bars in their own columns (one for the errors, one for the differences).
    # Short titles because the color bar columns are narrow (metric in the window
    # title). They must differ: pyvista shares the color map of bars with one title.
    for name, col, title in [("full", 2, "Error (mm)"), ("diff", 4, "Diff (mm)")]:
        plotter.subplot(0, col)
        plotter.add_scalar_bar(
            title=title,
            mapper=actors[name].mapper,
            color="black",
            vertical=True,
            position_x=0.35,
            position_y=0.2,
            height=0.6,
            width=0.25,
        )
    # Same view as cmb.visualization.plot_normal. Set on the first panel only:
    # link_views gives every panel its camera (all panels show the same surface).
    plotter.subplot(0, 0)
    plotter.camera.position = (0, -1, 0)
    plotter.camera.up = (0, 0, 1)
    plotter.camera.focal_point = pv.PolyData(verts).center
    plotter.reset_camera()
    plotter.camera.zoom(1.5)  # crop margins
    plotter.link_views()  # rotate/zoom all panels together
    plotter.render()  # make the Qt render window up to date for the screenshot
    return plotter


group_plotters = []  # keep references so the windows stay open
if make_3d_plots:
    cb_src = mne.read_source_spaces(simulation_src_file)[1]
    dense_idx = cerebellum_geo["dw_data"][simulation_cerebellum_subsampling]
    surfaces = {
        "inflated": (
            cerebellum_geo["verts_inflated_fs"][dense_idx],
            cerebellum_geo["dw_data"][f"{simulation_cerebellum_subsampling}_tris"],
            "inflated atlas",
        ),
        "folded": (cb_src["rr"], cb_src["tris"], f"{mesh_subject} mesh"),
    }
    for surface, (verts, tris, surface_label) in surfaces.items():
        plotter = plot_group_3d(
            verts,
            tris,
            window_title=f"{metric_label}, median over {len(subjects)} subjects, "
            f"{surface_label}",
        )
        save_screenshot(plotter, f"group_{surface}")
        group_plotters.append(plotter)

# %%
