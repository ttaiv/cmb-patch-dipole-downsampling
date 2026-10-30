# %% Imports
import os
import pickle
import warnings

import cmb
import matplotlib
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
    patch_set,
    simulation_cerebellum_subsampling,
)

# Interactive windows unless a backend is set (e.g. MPLBACKEND=Agg for headless runs).
if "MPLBACKEND" not in os.environ:
    matplotlib.use("qtagg")

import matplotlib.pyplot as plt
import seaborn as sns

os.environ["QT_QPA_PLATFORM"] = "xcb"

# %% Plot settings
src_types = ["full", "dipole"]
# Display names for the source spaces in plots.
src_type_labels = {"full": "full", "dipole": "patch-dipole"}
hue_order = [src_type_labels[src_type] for src_type in src_types]
pal = dict(zip(hue_order, ("#4C72B0", "#DD8452")))
x_label = "Distance from patch center (mm)"
sns.set_theme(style="whitegrid")

group_plots_dir.mkdir(parents=True, exist_ok=True)


def save_fig(fig: plt.Figure, name: str) -> None:
    """Save a figure as PNG to the group plots directory unless it already exists."""
    fname = group_plots_dir / f"{name}.png"
    if fname.exists() and not overwrite:
        print(f"Not overwriting existing {fname}")
        return
    fig.savefig(fname, dpi=300, bbox_inches="tight")
    print(f"Saved {fname}")


# %% Read results of all subjects.
results_df = pd.read_parquet(merged_localization_results_file)
excluded = sorted(set(results_df["subject"]) & set(excluded_subjects))
results_df = results_df[~results_df["subject"].isin(excluded)].copy()
subjects = sorted(results_df["subject"].unique())
print(f"Excluded subjects: {excluded}")
print(f"{len(subjects)} subjects in the analysis: {subjects}")

results_df["dist_from_center_mm"] = results_df["dist_from_center"] * 1000
results_df["in_cortex"] = results_df["source_space"] == "cortex"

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
if patch_set == "cmb":
    results_df["lobule"] = results_df["label_name"].str.replace(
        r"-\d+$", "", regex=True
    )
else:
    # Poisson patches are named by their center vertex. The subject meshes share the
    # vertex numbering of the atlas, so the CMB patch containing the center vertex
    # gives the lobule.
    vertex_lobule = np.empty(n_vertices, dtype=object)
    for label, lobule in zip(cmb_labels, cmb_lobules):
        vertex_lobule[label.vertices] = lobule
    results_df["lobule"] = vertex_lobule[results_df["label_name"].astype(int)]
assert results_df["lobule"].notna().all(), "Patch center outside the CMB patches."
# Fixed order for groupbys and plots
results_df["method"] = pd.Categorical(results_df["method"], categories=methods)
results_df["src_type"] = pd.Categorical(results_df["src_type"], categories=src_types)
results_df["src_label"] = results_df["src_type"].cat.rename_categories(src_type_labels)

# %% Distance from center statistics pooled over subjects and patches
print("Distance from center (mm), all subjects and patches:")
print(
    results_df.groupby(["method", "src_type"], observed=True)["dist_from_center_mm"]
    .describe()
    .round(2)
)

# %% Statistics per subject
subject_df = (
    results_df.groupby(["method", "subject", "src_type"], observed=True)
    .agg(
        median_mm=("dist_from_center_mm", "median"),
        mean_mm=("dist_from_center_mm", "mean"),
        cortex_pct=("in_cortex", "mean"),
    )
    .reset_index()
)
subject_df["cortex_pct"] *= 100
subject_df["src_label"] = subject_df["src_type"].cat.rename_categories(src_type_labels)

print("Per subject: median and mean distance (mm), % of peaks in cortex:")
print(
    subject_df.pivot(
        index=["method", "subject"],
        columns="src_type",
        values=["median_mm", "mean_mm", "cortex_pct"],
    ).round(1)
)


def get_subject_wide(method: str, value: str) -> pd.DataFrame:
    """One row per subject and one column per source space for a subject statistic."""
    return subject_df[subject_df["method"] == method].pivot(
        index="subject", columns="src_type", values=value
    )[src_types]


# %% Paired per-patch differences (negative = patch-dipole closer to the center)
paired_df = results_df.pivot(
    index=["method", "subject", "patch_idx", "lobule"],
    columns="src_type",
    values="dist_from_center_mm",
)
paired_df.columns = paired_df.columns.astype(str)
paired_df = paired_df.reset_index()
paired_df["diff_mm"] = paired_df["dipole"] - paired_df["full"]

print("Per subject: patch-dipole minus full distance per patch:")
print(
    paired_df.groupby(["method", "subject"], observed=True)["diff_mm"]
    .agg(
        median_diff_mm="median",
        mean_diff_mm="mean",
        dipole_closer_pct=lambda diff: 100 * (diff < 0).mean(),
    )
    .round(2)
)

# %% Wilcoxon signed-rank tests across subjects (subjects are the independent units)
stats_rows = []
for method in methods:
    for value in ("median_mm", "cortex_pct"):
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
fig, axes = plt.subplots(
    1, len(methods), figsize=(4.5 * len(methods), 5), sharey=True, squeeze=False
)
x = np.arange(len(src_types))
for ax, method in zip(axes[0], methods):
    wide = get_subject_wide(method, "median_mm")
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
    p = stats_df.loc[(method, "median_mm"), "p"]
    ax.set_title(f"{method}\nWilcoxon p = {p:.3g} (n = {len(wide)})")
axes[0, 0].set_ylabel("Subject median distance from patch center (mm)")
axes[0, 0].legend()
fig.tight_layout()
save_fig(fig, "subject_medians")
plt.show()

# %% Error distribution pooled over subjects
max_mm = 50  # a few outliers reach ~140 mm and would squeeze the histogram
bin_edges = np.arange(0, max_mm + 1, 1.0)

fig, axes = plt.subplots(
    1, len(methods), figsize=(6.5 * len(methods), 5.5), sharey=True, squeeze=False
)
for ax, method in zip(axes[0], methods):
    method_df = results_df[results_df["method"] == method]
    sns.histplot(
        data=method_df[method_df["dist_from_center_mm"] <= max_mm],
        x="dist_from_center_mm",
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
        dist = method_df.loc[method_df["src_type"] == src_type, "dist_from_center_mm"]
        stats_lines.append(
            f"{src_type_labels[src_type]}: median {dist.median():.1f} mm, "
            f"{(dist > max_mm).sum()} patches > {max_mm} mm not shown"
        )
    ax.set_title("\n".join([f"{method} ({len(subjects)} subjects)", *stats_lines]))
    ax.set_xlabel(x_label)
fig.tight_layout()
save_fig(fig, "error_distribution")
plt.show()

# %% Paired per-patch differences per subject
fig, axes = plt.subplots(
    len(methods), 1, figsize=(9, 3.5 * len(methods)), sharex=True, squeeze=False
)
for ax, method in zip(axes[:, 0], methods):
    sns.boxplot(
        data=paired_df[paired_df["method"] == method],
        x="subject",
        y="diff_mm",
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
fig.tight_layout()
save_fig(fig, "paired_difference_by_subject")
plt.show()

# %% Peaks in cortex per subject
fig, axes = plt.subplots(
    len(methods), 1, figsize=(9, 3.5 * len(methods)), sharex=True, squeeze=False
)
for ax, method in zip(axes[:, 0], methods):
    sns.barplot(
        data=subject_df[subject_df["method"] == method],
        x="subject",
        y="cortex_pct",
        order=subjects,
        hue="src_label",
        hue_order=hue_order,
        palette=pal,
        ax=ax,
    )
    p = stats_df.loc[(method, "cortex_pct"), "p"]
    ax.set_title(f"{method}: peaks in cortex (Wilcoxon p = {p:.3g})")
    ax.set_xlabel("")
    ax.set_ylabel("Peaks in cortex (%)")
    ax.legend(title=None)
axes[-1, 0].tick_params(axis="x", rotation=45)
fig.tight_layout()
save_fig(fig, "cortex_peaks")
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

fig, axes = plt.subplots(
    1, len(methods), figsize=(5 * len(methods), 9), sharey=True, squeeze=False
)
y = np.arange(len(lobule_order))
for ax, method in zip(axes[0], methods):
    lobule_diff = (
        paired_df[paired_df["method"] == method]
        .groupby("lobule")["diff_mm"]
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
fig.tight_layout()
save_fig(fig, "lobule_difference")
plt.show()

# %% Across-subject median on the cerebellar flatmap
# The subject meshes share the vertex numbering of the dense atlas mesh. Each
# subject's patch values are spread to the vertices of the patches (mean where
# patches overlap, NaN where there is no patch), then the median over subjects is
# taken for each vertex. For the CMB patches, which split the mesh and are the same
# for every subject, this is the median over subjects of each patch.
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


patch_values = paired_df.set_index(["method", "subject", "patch_idx"])
flatmap_data = {
    (method, column): patch_values_to_flatmap_data(patch_values.loc[method, column])
    for method in methods
    for column in ("full", "dipole", "diff_mm")
}
# Symmetric color limits for the differences, shared by the methods.
all_diffs = np.concatenate([flatmap_data[(method, "diff_mm")] for method in methods])
diff_lim = np.ceil(np.nanpercentile(np.abs(all_diffs), 95))

flatmaps = [
    ("full", "viridis", (0, 30), f"{x_label}, {src_type_labels['full']}"),
    ("dipole", "viridis", (0, 30), f"{x_label}, {src_type_labels['dipole']}"),
    ("diff_mm", "bwr", (-diff_lim, diff_lim), "Patch-dipole − full (mm)"),
]
for method in methods:
    for column, cmap, clim, title in flatmaps:
        fig = cmb.visualization.plot_flatmap(
            cerebellum_geo,
            flatmap_data[(method, column)],
            simulation_cerebellum_subsampling,
            cmap=cmap,
            clim=clim,
            show=False,
        )
        fig.suptitle(f"{method}: {title}\nmedian over {len(subjects)} subjects")
        save_fig(fig, f"flatmap_{method}_{column.removesuffix('_mm')}")
plt.show()

# %%
