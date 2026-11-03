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

# %% Settings and constants
group_plots_dir.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 110)  # characters per line before wrapping
sns.set_theme(style="whitegrid")

src_types = ["full", "dipole"]
# Display names for the source spaces in plots.
src_type_labels = {"full": "full", "dipole": "patch-dipole"}
hue_order = [src_type_labels[src_type] for src_type in src_types]
pal = dict(zip(hue_order, ("#4C72B0", "#DD8452")))
# Error metrics: key -> (result column in m, description)
metrics = {
    "seed": ("dist_from_seed", "distance from patch seed"),
    "patch": ("dist_from_patch", "distance from nearest patch vertex"),
}
# Define new columns in the results DataFrame for each metric in mm.
metric_mm_columns = [f"{key}_mm" for key in metrics]


# %% Helper functions
def metric_label(key: str) -> str:
    """Axis label of an error metric, e.g. 'Distance from patch seed (mm)'."""
    return f"{metrics[key][1].capitalize()} (mm)"


def save_fig(fig: Figure, name: str) -> None:
    """Save a figure as PNG to the group plots directory unless it already exists."""
    fname = group_plots_dir / f"{name}.png"
    if fname.exists() and not overwrite:
        print(f"Not overwriting existing {fname}")
        return
    fig.savefig(fname, dpi=300, bbox_inches="tight")
    print(f"Saved {fname}")


def save_screenshot(plotter: BasePlotter, name: str) -> None:
    """Save a 3D view as PNG to the group plots directory unless it already exists."""
    fname = group_plots_dir / f"{name}.png"
    if fname.exists() and not overwrite:
        print(f"Not overwriting existing {fname}")
        return
    plotter.screenshot(fname)
    print(f"Saved {fname}")


# %% Read results of all subjects and optionally exclude some subjects.
results_df = pd.read_parquet(merged_localization_results_file)
excluded = sorted(set(results_df["subject"]) & set(excluded_subjects))
results_df = results_df[~results_df["subject"].isin(excluded)].copy()
subjects = sorted(results_df["subject"].unique())
print(f"Excluded subjects: {excluded}")
print(f"{len(subjects)} subjects in the analysis: {subjects}")

# %% Preprocess the dataframe.
# Make new columns for each metric in mm and a boolean column for peaks in the cerebellum.
for key, (column, _) in metrics.items():
    results_df[f"{key}_mm"] = results_df[column] * 1000
results_df["in_cerebellum"] = results_df["peak_source_space"] == "cerebellum"

# Fixed order for groupbys and plots
results_df["method"] = pd.Categorical(results_df["method"], categories=methods)
results_df["src_type"] = pd.Categorical(results_df["src_type"], categories=src_types)
results_df["src_label"] = results_df["src_type"].cat.rename_categories(src_type_labels)

# %% Lobule of each patch from the CMB atlas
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

# %% Error statistics pooled over subjects and patches
for key in metrics:
    print(f"{metric_label(key)}, all subjects and patches:")
    print(
        results_df.groupby(["method", "src_type"], observed=True)[f"{key}_mm"]
        .describe()
        .round(2)
    )

# %% Statistics per subject
subject_df = (
    results_df.groupby(["method", "subject", "src_type"], observed=True)
    .agg(
        median_seed_mm=("seed_mm", "median"),
        median_patch_mm=("patch_mm", "median"),
        mean_seed_mm=("seed_mm", "mean"),
        mean_patch_mm=("patch_mm", "mean"),
        cerebellum_pct=("in_cerebellum", "mean"),
    )
    .reset_index()
)
subject_df["cerebellum_pct"] *= 100  # convert to percent
subject_df["src_label"] = subject_df["src_type"].cat.rename_categories(src_type_labels)

for key in metrics:
    print(
        f"Per subject: median and mean {metrics[key][1]} (mm), % of peaks in cerebellum:"
    )
    print(
        subject_df.pivot(
            index=["method", "subject"],
            columns="src_type",
            values=[f"median_{key}_mm", f"mean_{key}_mm", "cerebellum_pct"],
        ).round(1)
    )

# %% Paired per-patch differences (negative = patch-dipole closer to the patch)
paired_df = results_df.pivot(
    index=["method", "subject", "patch_idx", "lobule"],
    columns="src_type",
    values=metric_mm_columns,  # seed_mm and patch_mm
)
# Collapse the multiindex columns to e.g. dipole_seed_mm, full_patch_mm
paired_df.columns = [f"{src_type}_{value}" for value, src_type in paired_df.columns]
paired_df = paired_df.reset_index()

for key in metrics:
    paired_df[f"diff_{key}_mm"] = (
        paired_df[f"dipole_{key}_mm"] - paired_df[f"full_{key}_mm"]
    )

for key in metrics:
    print(f"Per subject: patch-dipole minus full {metrics[key][1]} per patch:")
    print(
        paired_df.groupby(["method", "subject"], observed=True)[f"diff_{key}_mm"]
        .agg(
            median_diff_mm="median",
            mean_diff_mm="mean",
            dipole_closer_pct=lambda diff: 100 * (diff < 0).mean(),
        )
        .round(2)
    )

# %% Wilcoxon signed-rank tests across subjects (subjects are the independent units)


def get_subject_wide(method: str, value: str) -> pd.DataFrame:
    """One row per subject and one column per source space for a subject statistic."""
    return subject_df[subject_df["method"] == method].pivot(
        index="subject", columns="src_type", values=value
    )[src_types]


stats_rows = []
for method in methods:
    for value in [*(f"median_{key}_mm" for key in metrics), "cerebellum_pct"]:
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
                "W": test.statistic,
                "p": test.pvalue,
            }
        )
stats_df = pd.DataFrame(stats_rows).set_index(["method", "measure"])
print("Paired Wilcoxon tests, patch-dipole vs. full, subject-level values:")
print(stats_df.round(4).to_string())

# %% Subject medians: full vs. patch-dipole
x = np.arange(len(src_types))
for key in metrics:
    fig, axes = plt.subplots(
        1, len(methods), figsize=(4.5 * len(methods), 5), sharey=True, squeeze=False
    )
    for ax, method in zip(axes[0], methods):
        wide = get_subject_wide(method, f"median_{key}_mm")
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
        p = stats_df.loc[(method, f"median_{key}_mm"), "p"]
        ax.set_title(f"{method}\nWilcoxon p = {p:.3g} (n = {len(wide)})")
    axes[0, 0].set_ylabel(f"Subject median {metrics[key][1]} (mm)")
    axes[0, 0].legend()
    fig.tight_layout()
    save_fig(fig, f"subject_medians_{key}")
plt.show()

# %% Error distribution per subject: full vs. patch-dipole
for key in metrics:
    fig, axes = plt.subplots(
        len(methods), 1, figsize=(9, 3.5 * len(methods)), sharex=True, squeeze=False
    )
    for ax, method in zip(axes[:, 0], methods):
        sns.boxplot(
            data=results_df[results_df["method"] == method],
            x="subject",
            y=f"{key}_mm",
            order=subjects,
            hue="src_label",
            hue_order=hue_order,
            palette=pal,
            showfliers=False,  # long tails up to ~140 mm would squeeze the boxes
            ax=ax,
        )
        p = stats_df.loc[(method, f"median_{key}_mm"), "p"]
        ax.set_title(f"{method} (Wilcoxon p = {p:.3g}, outliers not shown)")
        ax.set_xlabel("")
        ax.set_ylabel(metric_label(key))
        ax.legend(title=None)
    axes[-1, 0].tick_params(axis="x", rotation=45)
    fig.tight_layout()
    save_fig(fig, f"subject_distributions_{key}")
plt.show()

# %% Paired per-patch errors per subject (one line per patch)
offset = 0.2  # full at subject tick - offset, patch-dipole at + offset
jitter = 0.07  # half-width of the random x jitter of the points
# Fixed y limit (mm) for both methods; the long sLORETA tail (~5% of patches > 50 mm)
# would squeeze the bulk of the data with a percentile-based limit.
ymax = 40
rng = np.random.default_rng(0)
for key in metrics:
    fig, axes = plt.subplots(
        len(methods), 1, figsize=(12, 4 * len(methods)), sharex=True, squeeze=False
    )
    for ax, method in zip(axes[:, 0], methods):
        method_df = paired_df[paired_df["method"] == method]
        x = method_df["subject"].map({s: i for i, s in enumerate(subjects)}).to_numpy()
        full = method_df[f"full_{key}_mm"].to_numpy()
        dipole = method_df[f"dipole_{key}_mm"].to_numpy()
        # Slope from full (left) to patch-dipole (right); negative = dipole closer.
        slope = dipole - full
        x_full = x - offset + rng.uniform(-jitter, jitter, len(x))
        x_dipole = x + offset + rng.uniform(-jitter, jitter, len(x))
        # Random drawing order so that neither the steep nor the flat lines (nor the
        # last subjects in the data) systematically cover the others.
        order = rng.permutation(len(slope))
        segments = np.stack(
            [np.column_stack([x_full, full]), np.column_stack([x_dipole, dipole])],
            axis=1,
        )[order]
        slope_lim = np.percentile(np.abs(slope), 95)
        norm = Normalize(-slope_lim, slope_lim)
        lines = LineCollection(
            segments, cmap="bwr", norm=norm, linewidths=0.2, alpha=0.25
        )
        lines.set_array(slope[order])
        ax.add_collection(lines)
        ax.scatter(
            np.concatenate([x_full, x_dipole]),
            np.concatenate([full, dipole]),
            s=0.5,
            color="0.4",
            linewidths=0,
            zorder=3,
        )
        errors = np.concatenate([full, dipole])
        ax.set_ylim(0, ymax)
        ax.set_xticks(np.arange(len(subjects)), subjects)
        p = stats_df.loc[(method, f"median_{key}_mm"), "p"]
        ax.set_title(
            f"{method} (Wilcoxon p = {p:.3g}, {(errors > ymax).sum()} of "
            f"{len(errors)} points > {ymax:.0f} mm cut off)"
        )
        ax.set_ylabel(metric_label(key))
        # Color bar without the line transparency so its colors stay readable.
        fig.colorbar(
            ScalarMappable(norm=norm, cmap="bwr"),
            ax=ax,
            label="Slope: patch-dipole − full (mm)",
        )
    axes[-1, 0].tick_params(axis="x", rotation=45)
    fig.tight_layout()
    save_fig(fig, f"subject_paired_patches_{key}")
plt.show()

# %% Error distribution pooled over subjects
max_mm = 50  # a few outliers reach ~140 mm and would squeeze the histogram
bin_edges = np.arange(0, max_mm + 1, 1.0)

max_diff_mm = 30  # a few patches differ by > 100 mm and would squeeze the histogram
diff_bin_edges = np.arange(-max_diff_mm, max_diff_mm + 1, 1.0)

for key in metrics:
    column = f"{key}_mm"
    # Top row: errors of both source spaces, bottom row: their paired differences.
    fig, axes = plt.subplots(
        2, len(methods), figsize=(6.5 * len(methods), 11), sharey="row", squeeze=False
    )
    for ax, method in zip(axes[0], methods):
        method_df = results_df[results_df["method"] == method]
        sns.histplot(
            data=method_df[method_df[column] <= max_mm],
            x=column,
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
            dist = method_df.loc[method_df["src_type"] == src_type, column]
            stats_lines.append(
                f"{src_type_labels[src_type]}: median {dist.median():.1f} mm, "
                f"{(dist > max_mm).sum()} patches > {max_mm} mm not shown"
            )
        ax.set_title("\n".join([f"{method} ({len(subjects)} subjects)", *stats_lines]))
        ax.set_xlabel(metric_label(key))
    for ax, method in zip(axes[1], methods):
        method_df = paired_df[paired_df["method"] == method]
        # Positive = patch-dipole closer.
        diff = method_df[f"full_{key}_mm"] - method_df[f"dipole_{key}_mm"]
        shown = diff.abs() <= max_diff_mm
        sns.histplot(
            x=diff[shown], bins=diff_bin_edges, element="step", color="0.5", ax=ax
        )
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
                    f"{method}: full − patch-dipole",
                    f"patch-dipole closer in {100 * (diff > 0).mean():.0f}% of patches",
                    (
                        f"{(~shown).sum()} patches with |difference| > {max_diff_mm} "
                        "mm not shown"
                    ),
                ]
            )
        )
        ax.set_xlabel(f"Full − patch-dipole, {metrics[key][1]} (mm)")
        ax.legend()
    fig.tight_layout()
    save_fig(fig, f"error_distribution_{key}")
plt.show()

# %% Paired per-patch differences per subject
for key in metrics:
    fig, axes = plt.subplots(
        len(methods), 1, figsize=(9, 3.5 * len(methods)), sharex=True, squeeze=False
    )
    for ax, method in zip(axes[:, 0], methods):
        sns.boxplot(
            data=paired_df[paired_df["method"] == method],
            x="subject",
            y=f"diff_{key}_mm",
            order=subjects,
            color=pal["patch-dipole"],
            showfliers=False,
            ax=ax,
        )
        ax.axhline(0, color="black", linewidth=1)
        ax.set_title(f"{method} (negative = patch-dipole closer, outliers not shown)")
        ax.set_xlabel("")
        ax.set_ylabel("Patch-dipole − full (mm)")
    axes[-1, 0].tick_params(axis="x", rotation=45)
    fig.suptitle(metric_label(key))
    fig.tight_layout()
    save_fig(fig, f"paired_difference_by_subject_{key}")
plt.show()

# %% Peaks in cerebellum per subject
fig, axes = plt.subplots(
    len(methods), 1, figsize=(9, 3.5 * len(methods)), sharex=True, squeeze=False
)
for ax, method in zip(axes[:, 0], methods):
    sns.barplot(
        data=subject_df[subject_df["method"] == method],
        x="subject",
        y="cerebellum_pct",
        order=subjects,
        hue="src_label",
        hue_order=hue_order,
        palette=pal,
        ax=ax,
    )
    p = stats_df.loc[(method, "cerebellum_pct"), "p"]
    ax.set_title(f"{method}: peaks in cerebellum (Wilcoxon p = {p:.3g})")
    ax.set_xlabel("")
    ax.set_ylabel("Peaks in cerebellum (%)")
    ax.legend(title=None)
axes[-1, 0].tick_params(axis="x", rotation=45)
fig.tight_layout()
save_fig(fig, "cerebellum_peaks")
plt.show()

# %% Median per-patch difference by lobule, pooled over subjects
# Patches of every subject (the Poisson patches differ between subjects).
patches_df = results_df.drop_duplicates(["subject", "patch_idx"])
# Mean number of patches per subject in each lobule.
patches_per_lobule = patches_df["lobule"].value_counts() / len(subjects)
# Lobules in CMB patch order.
lobule_order = [
    lobule for lobule in cmb_lobules.unique() if lobule in patches_per_lobule.index
]
assert len(lobule_order) == len(patches_per_lobule), "Unknown lobule in results."

y = np.arange(len(lobule_order))
for key in metrics:
    fig, axes = plt.subplots(
        1, len(methods), figsize=(5 * len(methods), 9), sharey=True, squeeze=False
    )
    for ax, method in zip(axes[0], methods):
        lobule_diff = (
            paired_df[paired_df["method"] == method]
            .groupby("lobule")[f"diff_{key}_mm"]
            .median()
            .reindex(lobule_order)
        )
        colors = np.where(lobule_diff < 0, pal["patch-dipole"], pal["full"])
        ax.barh(y, lobule_diff, color=colors)
        ax.axvline(0, color="black", linewidth=1)
        # Leave room on both sides of zero so the zero line shows.
        ax.use_sticky_edges = False
        ax.margins(x=0.05)
        ax.set_title(method)
        ax.set_xlabel("Median patch-dipole − full (mm)")
    axes[0, 0].set_yticks(
        y, [f"{lobule} ({patches_per_lobule[lobule]:.0f})" for lobule in lobule_order]
    )
    axes[0, 0].invert_yaxis()
    fig.suptitle(metric_label(key))
    fig.tight_layout()
    save_fig(fig, f"lobule_difference_{key}")
plt.show()

# %% Across-subject median on the cerebellar flatmap
# The subject meshes share the vertex numbering of the dense atlas mesh. Each
# subject's patch values are spread to the vertices of the patches (mean where
# patches overlap, NaN where there is no patch), then the median over subjects is
# taken for each vertex.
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


error_clim = (0, 30)  # mm; a few outliers reach ~140 mm and would wash out the colors
# Columns of the grouped figures: data name -> panel label.
panel_labels = {
    "full": src_type_labels["full"],
    "dipole": src_type_labels["dipole"],
    "diff": "patch-dipole − full",
}
diff_label = "Patch-dipole − full (mm)"


def get_color_map(name: str, diff_lim: float) -> tuple[str, tuple[float, float]]:
    """Color map and limits of a column: the errors share one, the differences have
    their own (symmetric, ±diff_lim)."""
    if name == "diff":
        return "bwr", (-diff_lim, diff_lim)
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
        )
    cmb.visualization._draw_anatomical_annotations(ax)
    ax.set_aspect("equal")
    ax.axis("off")


patch_values = paired_df.set_index(["method", "subject", "patch_idx"])
# Per-vertex data and difference color limit of each metric, reused by the 3D views.
vertex_data = {}
for key in metrics:
    # Flatmaps of the full and patch-dipole errors and of their difference.
    columns = {
        "full": f"full_{key}_mm",
        "dipole": f"dipole_{key}_mm",
        "diff": f"diff_{key}_mm",
    }
    flatmap_data = {
        (method, name): patch_values_to_flatmap_data(patch_values.loc[method, column])
        for method in methods
        for name, column in columns.items()
    }
    # Symmetric color limits for the differences, shared by the methods.
    all_diffs = np.concatenate([flatmap_data[(method, "diff")] for method in methods])
    diff_lim = np.ceil(np.nanpercentile(np.abs(all_diffs), 95))
    vertex_data[key] = (flatmap_data, diff_lim)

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
        ("error", axes[:, :2], metric_label(key)),
        ("diff", axes[:, 2], diff_label),
    ]:
        cmap, clim = get_color_map(name, diff_lim)
        fig.colorbar(
            ScalarMappable(norm=Normalize(*clim), cmap=cmap),
            ax=colorbar_axes,
            label=colorbar_label,
            shrink=0.6,
        )
    fig.suptitle(f"{metric_label(key)}, median over {len(subjects)} subjects")
    save_fig(fig, f"group_flatmap_{key}")
plt.show()

# %% Across-subject median in 3D: inflated atlas and one subject's folded mesh
# The same per-vertex data as the flatmaps. The folded mesh is the dense cerebellar
# source space of the config subject, which has the vertex numbering of the atlas.


def plot_group_3d(
    verts: np.ndarray,
    tris: np.ndarray,
    flatmap_data: dict,
    diff_lim: float,
    window_title: str,
) -> pvqt.BackgroundPlotter:
    """Grouped 3D view of one metric: rows methods, columns full, dipole, difference."""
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
group_plotters = []  # keep references so the windows stay open
for key, (flatmap_data, diff_lim) in vertex_data.items():
    for surface, (verts, tris, surface_label) in surfaces.items():
        plotter = plot_group_3d(
            verts,
            tris,
            flatmap_data,
            diff_lim,
            window_title=f"{metric_label(key)}, median over {len(subjects)} "
            f"subjects, {surface_label}",
        )
        save_screenshot(plotter, f"group_{surface}_{key}")
        group_plotters.append(plotter)

# %%
