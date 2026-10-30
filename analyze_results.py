# %% Imports
# %% Imports
import os
import pickle

import cmb
import matplotlib
import mne
import numpy as np
import pandas as pd
import pyvista as pv

import helpers
from config import (
    cmb_dir,
    forward_1_layer_file,
    forward_3_layer_file,
    get_localization_results_file,
    get_source_estimate_file,
    inverse_cerebellum_subsampling,
    methods,
    patch_set,
    peak_time,
    simulated_stc_dir,
    simulation_cerebellum_subsampling,
    simulation_patches_file,
    subject,
)

matplotlib.use("qtagg")

import matplotlib.pyplot as plt
import seaborn as sns

os.environ["QT_QPA_PLATFORM"] = "xcb"


# %% Helper functions
def add_marker(
    plotter: pv.Plotter,
    position,
    radius: float = 0.002,
    color: str = "red",
    label: str | None = None,
    name: str = "marker",
) -> pv.Plotter:
    """Add a spherical marker (and optional text label) at a 3D position."""
    position = np.asarray(position, dtype=float)
    sphere = pv.Sphere(radius=radius, center=position)
    plotter.add_mesh(sphere, color=color, name=name, pickable=False)

    if label is not None:
        plotter.add_point_labels(
            [position],
            [label],
            font_size=18,
            text_color="black",
            show_points=False,
            shape_opacity=0.6,
            always_visible=True,
            name=f"{name}_label",
        )
    return plotter


# %% Read results.
results_list = []
for method in methods:
    for src_type in ("full", "dipole"):
        localization_results_file = get_localization_results_file(method, src_type)
        df = pd.read_parquet(localization_results_file).assign(
            method=method, src_type=src_type
        )
        results_list.append(df)

results_df = pd.concat(results_list, ignore_index=True)

# Convert to mm.
results_df["dist_from_center_mm"] = results_df["dist_from_center"] * 1000
src_types = ["full", "dipole"]
# Display names for the source spaces in plots.
src_type_labels = {"full": "full", "dipole": "patch-dipole"}
# Fixed order for groupbys and plots
results_df["method"] = pd.Categorical(results_df["method"], categories=methods)
results_df["src_type"] = pd.Categorical(results_df["src_type"], categories=src_types)

# %% See distance from center statistics
print("Distance from center (mm) statistics:")
print(
    results_df.groupby(["method", "src_type"], observed=True)["dist_from_center_mm"]
    .describe()
    .round(2)
)

# %% See how many peaks ended to cerebellum
print("Peaks in cerebellum vs. cortex:")
print(
    results_df.groupby(["method", "src_type"], observed=True)["source_space"]
    .value_counts()
    .unstack()
)

# %%
hue_order = [src_type_labels[src_type] for src_type in src_types]
pal = dict(zip(hue_order, ("#4C72B0", "#DD8452")))
# Make shared histogram bins.
bin_edges = np.histogram_bin_edges(results_df["dist_from_center_mm"], bins="auto")

x_label = "Distance from patch center (mm)"

sns.set_theme(style="whitegrid")
# One histogram per method.
fig, axes = plt.subplots(
    1, len(methods), figsize=(6.5 * len(methods), 5.5), sharey=True, squeeze=False
)

for col, method in enumerate(methods):
    method_df = results_df[results_df["method"] == method]
    ax = axes[0, col]

    sns.histplot(
        data=method_df.assign(
            src_type=method_df["src_type"].cat.rename_categories(src_type_labels)
        ),
        x="dist_from_center_mm",
        hue="src_type",
        hue_order=hue_order,
        palette=pal,
        bins=bin_edges,
        common_norm=False,
        element="step",
        alpha=0.3,
        ax=ax,
    )
    # Summary statistics of each source space in the title.
    stats_lines = []
    for src_type in src_types:
        dist = method_df.loc[method_df["src_type"] == src_type, "dist_from_center_mm"]
        stats_lines.append(
            f"{src_type_labels[src_type]}: mean {dist.mean():.1f} ± {dist.std():.1f} mm, "
            f"median {dist.median():.1f} mm"
        )
    ax.set_title("\n".join([method, *stats_lines]))
    ax.set_xlabel(x_label)

fig.tight_layout()
plt.show()

# %% Plot localization error on the cerebellum surface.
with open(cmb_dir / "data" / "cerebellum_geo", "rb") as f:
    cerebellum_geo = pickle.load(f)
# The values are per simulated patch, whose vertices index the simulation (dense)
# cerebellum, so they are shown on the ground truth source space.
fwd_gt = mne.read_forward_solution(forward_3_layer_file)
cb_fwd_src = fwd_gt["src"][1]


# %%
clim = (0, 30)  # mm; a few outliers reach ~140 mm and would wash out the colors

# %%
for method in methods:
    for src_type in src_types:
        method_src_df = results_df[
            (results_df["method"] == method) & (results_df["src_type"] == src_type)
        ]
        # Finish this, do nice plot?, do draft final result plots...
        surface_errors = helpers.patch_values_to_surface()

        # 2D flatmap (matplotlib)
        """
        fig = cmb.visualization.plot_flatmap(
            cerebellum_geo,
            surface_errors,
            simulation_cerebellum_subsampling,
            cmap="viridis",
            clim=clim,
            show=False,
        )
        fig.suptitle(
            f"Distance from patch center (mm): {method}, {src_type_labels[src_type]}"
        )
        """
        # 3D view (pyvista)
        plotter = cmb.visualization.plot_normal(
            src_cerebellum=cb_fwd_src,
            cerebellum_data=surface_errors,
            cmap="viridis",
            clim=clim,
            show=True,
            backend="pyvistaqt",
        )
        plotter.add_text(
            f"Distance from patch center (mm)\n{method}, {src_type_labels[src_type]}",
            position="upper_left",
            font_size=12,
            color="black",
        )
plt.show()

# %%
import pyvistaqt as pvqt

cb_faces_pv = np.column_stack([np.full(len(cb_fwd_src["tris"]), 3), cb_fwd_src["tris"]])

# Rows: source spaces, columns: methods, plus a narrow last column for the color bar.
n_rows, n_cols = len(src_types), len(methods)
plotter = pvqt.BackgroundPlotter(
    shape=(n_rows, n_cols + 1),
    col_weights=[1] * n_cols + [0.18],
    groups=[(np.s_[:], n_cols)],  # color bar column spans all rows
    window_size=(1400, 900),
    border=False,
)
plotter.set_background("white")
for row, src_type in enumerate(src_types):
    for col, method in enumerate(methods):
        method_src_df = results_df[
            (results_df["method"] == method) & (results_df["src_type"] == src_type)
        ]
        surface_ple = helpers.patch_values_to_surface(
            patch_df=method_src_df,
            values_column="dist_from_center_mm",
            fwd_cerebellum_src=cb_fwd_src,
            cerebellum_geo=cerebellum_geo,
            cerebellum_subsampling=simulation_cerebellum_subsampling,
        )

        plotter.subplot(row, col)
        mesh = pv.PolyData(cb_fwd_src["rr"], cb_faces_pv)
        mesh.point_data["ple_mm"] = surface_ple
        actor = plotter.add_mesh(
            mesh, scalars="ple_mm", cmap="viridis", clim=clim, show_scalar_bar=False
        )
        plotter.add_text(
            f"{method}, {src_type_labels[src_type]}", font_size=10, color="black"
        )
        # Same view as cmb.visualization.plot_normal.
        plotter.camera.position = (0, -1, 0)
        plotter.camera.up = (0, 0, 1)
        plotter.camera.focal_point = mesh.center
        plotter.reset_camera()
        plotter.camera.zoom(1.7)  # crop margins; above ~1.8 the edges get clipped

# Shared color bar in its own column (all panels use the same clim).
plotter.subplot(0, n_cols)
plotter.add_scalar_bar(
    title="PLE (mm)",
    mapper=actor.mapper,
    color="black",
    vertical=True,
    position_x=0.35,
    position_y=0.2,
    height=0.6,
    width=0.25,
)
plotter.link_views()  # rotate/zoom all four together

# %%

# --- STOP HERE ---

# %%
results_df


# %%
from importlib import reload

reload(helpers)

_, mask = helpers.remove_outliers_iqr(results_full["dist_from_center"])
results_full_no_outliers = results_full[mask]
print(
    f"Removed {len(results_full) - len(results_full_no_outliers)} outliers from full results."
)

(results_full_no_outliers["dist_from_center"] * 1000).describe()

# %%
_, mask = helpers.remove_outliers_iqr(results_dipole["dist_from_center"])
results_dipole_no_outliers = results_dipole[mask]
print(
    f"Removed {len(results_dipole) - len(results_dipole_no_outliers)} outliers from dipole results."
)

(results_dipole_no_outliers["dist_from_center"] * 1000).describe()

# %%
with open(cmb_dir / "data" / "cerebellum_geo", "rb") as f:
    cerebellum_geo = pickle.load(f)

# Simulated patches, they index the simulation (dense) cerebellum.
cerebellum_labels = helpers.load_simulation_patches(
    patch_set, cmb_dir, simulation_cerebellum_subsampling, simulation_patches_file
)

fwd_gt = mne.read_forward_solution(forward_3_layer_file)
fwd_full = mne.read_forward_solution(forward_1_layer_file)

# %%
# The subsampling is given per call: dense for ground truth, sparse for estimates.
plot_data_params = {
    "time_point": peak_time,
    "cerebellum_geo": cerebellum_geo,
    "cerebellum_idx": 1,
    "cortex_smooth": None,
    "cerebellum_smooth": 0,
}


def plot_ground_truth_for_patch(patch_idx: int, fwd_dense: mne.Forward) -> pv.Plotter:
    label_activation = np.load(simulated_stc_dir / f"patch_{patch_idx}.npy")
    label = cerebellum_labels[patch_idx]
    vertex_indices, _ = helpers.cerebellum_label_to_forward_indices(
        label=label,
        fwd_src=fwd_dense["src"],
        cerebellum_idx=1,
    )
    ground_truth_data = np.zeros((fwd_dense["nsource"], 500), dtype=np.float64)
    ground_truth_data[vertex_indices, :] = label_activation
    gt_stc = mne.SourceEstimate(
        data=ground_truth_data,
        vertices=[fwd_dense["src"][0]["vertno"], fwd_dense["src"][1]["vertno"]],
        tmin=0,
        tstep=0.001,
        subject=subject,
    )
    # Extract temporally peak activation.
    _, cerebellum_data_gt = cmb.get_plot_data_from_stc(
        stc=gt_stc,
        fwd_src=fwd_dense["src"],
        cerebellum_subsampling=simulation_cerebellum_subsampling,
        **plot_data_params,
    )
    plotter_gt = cmb.visualization.plot_normal(
        src_cerebellum=fwd_dense["src"][1],
        cerebellum_data=cerebellum_data_gt,
        src_cortex=fwd_dense["src"][0],
        cortex_data=None,
        cmap="Reds",
        backend="pyvistaqt",
    )
    return plotter_gt


# %% Plot one by one
patch_idx = 714
cerebellum_label = cerebellum_labels[patch_idx]

# Ground truth
gt_plotter = plot_ground_truth_for_patch(
    patch_idx=patch_idx,
    fwd_dense=fwd_gt,
)
gt_plotter.enable_depth_peeling()
gt_plotter.actors["cerebellum_mesh"].prop.opacity = 0.4
patch_center = results_full.loc[patch_idx, "label_center"]
add_marker(
    plotter=gt_plotter,
    position=patch_center,
    radius=0.002,
    color="blue",
    label=None,
    name="marker",
)

# Plot estimate.

distance_from_center = results_full.loc[patch_idx, "dist_from_center"]
print(f"Patch {patch_idx}: Distance from center = {distance_from_center * 1000:.2f} mm")

estimate_full = mne.read_source_estimate(
    get_source_estimate_file(method, "full", patch_idx)
)
assert isinstance(estimate_full, mne.SourceEstimate)

cortex_data, cerebellum_data = cmb.get_plot_data_from_stc(
    stc=estimate_full,
    fwd_src=fwd_full["src"],
    cerebellum_subsampling=inverse_cerebellum_subsampling,
    **plot_data_params,
)
plotter = cmb.visualization.plot_normal(
    src_cerebellum=fwd_full["src"][1],
    cerebellum_data=cerebellum_data,
    src_cortex=fwd_full["src"][0],
    cortex_data=cortex_data,
    cmap="Reds",
    backend="pyvistaqt",
)
plotter.enable_depth_peeling()
plotter.actors["cerebellum_mesh"].prop.opacity = 0.4
peak_vertex_pos = results_full.loc[patch_idx, "peak_pos"]
add_marker(
    plotter=plotter,
    position=peak_vertex_pos,
    radius=0.002,
    color="green",
    label=None,
    name="marker",
)
add_marker(
    plotter=plotter,
    position=patch_center,
    radius=0.002,
    color="blue",
    label=None,
    name="center",
)

# %%


# %% Plot

cortex_data_full, cerebellum_data_full = cmb.get_plot_data_from_stc(
    stc=estimate_full,
    fwd_src=fwd_full["src"],
    cerebellum_subsampling=inverse_cerebellum_subsampling,
    **plot_data_params,
)
cortex_data_dipole, cerebellum_data_dipole = cmb.get_plot_data_from_stc(
    stc=estimate_dipole,
    fwd_src=fwd_dipole["src"],
    cerebellum_subsampling=inverse_cerebellum_subsampling,
    **plot_data_params,
)

global_max = max(
    np.max(cortex_data_full),
    np.max(cerebellum_data_full),
    np.max(cortex_data_dipole),
    np.max(cerebellum_data_dipole),
)
# %%
plotter_full = cmb.visualization.plot_normal(
    src_cerebellum=fwd_full["src"][1],
    cerebellum_data=cerebellum_data_full,
    src_cortex=fwd_full["src"][0],
    cortex_data=cortex_data_full,
    cmap="Reds",
    clim=(0, global_max),
    show=False,
)
add_marker(
    plotter=plotter_full,
    position=fwd_full["src"][1]["rr"][peak_vertex_full],
    radius=0.005,
    color="blue",
    label=None,
    name="marker",
)
plotter_full.actors["cerebellum_mesh"].prop.opacity = 0.4
plotter_full.show()

# %%

plotter_dipole = cmb.visualization.plot_normal(
    src_cerebellum=fwd_dipole["src"][1],
    cerebellum_data=cerebellum_data_dipole,
    src_cortex=fwd_dipole["src"][0],
    cortex_data=cortex_data_dipole,
    cmap="Reds",
    clim=(0, global_max),
    show=False,
)
add_marker(
    plotter=plotter_dipole,
    position=fwd_dipole["src"][1]["rr"][peak_vertex_dipole],
    radius=0.002,
    color="red",
    label=None,
    name="marker",
)
plotter_dipole.show()
