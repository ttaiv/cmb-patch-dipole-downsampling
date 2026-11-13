# %% Imports
import os
import pickle

import cmb
import joblib
import matplotlib.pyplot as plt
import mne
import numpy as np
import pyvista as pv
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from config import (
    TEXTWIDTH_IN,
    cmb_dir,
    forward_1_layer_file,
    forward_3_layer_file,
    forward_dipole_file,
    get_source_estimate_file,
    inverse_cerebellum_subsampling,
    methods,
    overwrite,
    peak_time,
    pipeline_figure_plots_dir,
    set_plot_style,
    simulated_evoked_file,
    simulated_stc_dir,
    simulation_cerebellum_subsampling,
    simulation_patches_file,
    subject,
)

# VTK renders through X11, so Qt must use xcb on Wayland too.
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

# %% Settings
# Simulated (Poisson) patch to show: index into simulation_patches_file of the config
# subject (config.subject, overridable with the SUBJECT environment variable).
patch_idx = 443

src_types = ("full", "dipole")
cmap = "Reds"

for extension in ("png", "pdf", "svg"):
    (pipeline_figure_plots_dir / extension).mkdir(parents=True, exist_ok=True)

set_plot_style()


def save_fig(fig: Figure, name: str) -> None:
    """Save a figure as PNG, PDF and SVG, without overwriting existing files."""
    for extension in ("png", "pdf", "svg"):
        fname = pipeline_figure_plots_dir / extension / f"{name}.{extension}"
        if fname.exists() and not overwrite:
            print(f"Not overwriting existing {fname}")
            continue
        fig.savefig(fname, dpi=300, bbox_inches="tight", pad_inches=0.01)
        print(f"Saved {fname}")


# %% Load data
with open(cmb_dir / "data" / "cerebellum_geo", "rb") as f:
    cerebellum_geo = pickle.load(f)


# Simulated patch, its vertices index the simulation (dense) cerebellar mesh.
label: mne.Label = joblib.load(simulation_patches_file)[patch_idx]
# Source spaces as in the forward solutions (after mindist), so that vertno matches
# the rows of the simulated data and the estimates.
src_simulation = mne.read_source_spaces(forward_3_layer_file, verbose="error")[1]
src_estimate = {
    "full": mne.read_source_spaces(forward_1_layer_file, verbose="error"),
    "dipole": mne.read_source_spaces(forward_dipole_file, verbose="error"),
}

# %% Ground truth on the dense mesh
# One row per patch source (vertno order). The waveform peaks at 1, so the maximum
# over time is the moment at the peak. Vertices without a source (mindist) stay 0.
label_data = np.load(simulated_stc_dir / f"patch_{patch_idx}.npy")
patch_sources = src_simulation["vertno"][
    np.isin(src_simulation["vertno"], label.vertices)
]
gt_surface = np.zeros(src_simulation["np"])
gt_surface[patch_sources] = label_data.max(axis=1) * 1e9  # nAm

# %% Source estimates
# Full: values on the sparse mesh. Patch-dipole: one value per dipole, drawn as a
# point at the dipole's vertex to show how sparse the source space is.
n_sparse = src_estimate["full"][1]["np"]
# Dipole positions on the inflated sparse mesh.
dipole_positions = cerebellum_geo["verts_inflated_fs"][
    cerebellum_geo["dw_data"][inverse_cerebellum_subsampling]
][src_estimate["dipole"][1]["vertno"]]

estimate_values = {}
for method in methods:
    for src_type in src_types:
        src = src_estimate[src_type]
        estimate = mne.read_source_estimate(
            get_source_estimate_file(method, src_type, patch_idx)
        )
        assert estimate.data is not None
        # Cropped to the peak time in source_estimate.py.
        cerebellum_data = estimate.data[src[0]["nuse"] :, 0]
        if src_type == "full":
            # Fills the vertices without a source from their neighbors.
            surface = cmb.visualization.morph_cerebellum_data(
                cerebellum_data,
                src[1],  # pyright: ignore[reportArgumentType]
                cerebellum_geo,
                inverse_cerebellum_subsampling,
            )
        else:
            surface = cerebellum_data  # one value per dipole, in vertno order
        estimate_values[method, src_type] = surface

# %% Render the inflated cerebellum off-screen
# Outline of the simulated patch. The dense and sparse inflated meshes are in the
# same atlas frame, so it fits on both.
patch_outline = (
    pv.PolyData.from_regular_faces(
        cerebellum_geo["verts_inflated_fs"][
            cerebellum_geo["dw_data"][simulation_cerebellum_subsampling]
        ],
        cerebellum_geo["dw_data"][f"{simulation_cerebellum_subsampling}_tris"],
    )
    .extract_points(label.vertices, adjacent_cells=False)
    .extract_surface(algorithm="dataset_surface")
    .extract_feature_edges(
        boundary_edges=True,
        feature_edges=False,
        manifold_edges=False,
        non_manifold_edges=False,
    )
)


def render_inflated(
    surface: np.ndarray,
    subsampling: str,
    clim: tuple[float, float],
    point_values: np.ndarray | None = None,
) -> np.ndarray:
    """Posterior view of the inflated cerebellum with the patch outline.

    With point_values, the surface is grey and the values are drawn as points at the
    dipole positions instead.
    """
    plotter = cmb.visualization.plot_inflated(
        cerebellum_geo,
        surface,
        subsampling=subsampling,  # pyright: ignore[reportArgumentType]
        cmap=cmap,
        clim=clim,
        show=False,
        offscreen=True,
    )
    if point_values is not None:
        surface_actor = plotter.actors["cerebellum_mesh"]
        surface_actor.mapper.scalar_visibility = False  # pyright: ignore[reportAttributeAccessIssue]
        surface_actor.prop.color = dipole_surface_color  # pyright: ignore[reportAttributeAccessIssue]
        # Slightly towards the camera (-z) so that the points are not half hidden in
        # the surface.
        offset = np.array([0, 0, -0.005 * np.ptp(dipole_positions, axis=0).max()])
        plotter.add_points(
            dipole_positions + offset,
            scalars=point_values,
            cmap=cmap,
            clim=clim,
            point_size=dipole_point_size,
            render_points_as_spheres=True,
            show_scalar_bar=False,
        )
    plotter.add_mesh(
        patch_outline, color="black", line_width=3, render_lines_as_tubes=True
    )
    # Posterior view of the inflated atlas mesh (as in plot_dipole_fit_results.py).
    center = np.array(plotter.center)
    plotter.camera.focal_point = center
    plotter.camera.position = center + (0, 0, -1)
    plotter.camera.up = (0, 1, 0)
    plotter.reset_camera()  # pyright: ignore[reportCallIssue]
    plotter.remove_scalar_bar()  # pyright: ignore[reportCallIssue]
    image = plotter.screenshot(None, return_img=True)
    assert image is not None
    plotter.close()
    return image


def crop_white(images: list[np.ndarray]) -> list[np.ndarray]:
    """Crop the white background, with the same box for all images (same view)."""
    content = np.any([(image[..., :3] < 250).any(axis=-1) for image in images], axis=0)
    rows, cols = np.nonzero(content)
    return [
        image[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]
        for image in images
    ]


# %% Figure: simulated patch
gt_clim = (0.0, float(gt_surface.max()))
(gt_image,) = crop_white(
    [render_inflated(gt_surface, simulation_cerebellum_subsampling, gt_clim)]
)
# Final size in the combined pipeline figure, so that it is placed unscaled and its
# fonts match the other panels. Top row of the text width (5.59 in): simulated source
# 1.45 in and evoked responses in the rest (plot_evoked.py). The arrow between them
# goes above the simulated source, so there is no gap for it.
fig, ax = plt.subplots(figsize=(1.45, 1.3), layout="constrained", dpi=300)
ax.imshow(gt_image)
ax.axis("off")
fig.colorbar(
    ScalarMappable(norm=Normalize(*gt_clim), cmap=cmap),
    ax=ax,
    label="nAm",
    location="left",
    shrink=0.8,
)
save_fig(fig, f"pipeline_simulated_{subject}_patch{patch_idx}")
plt.show()

# %% Figure: simulated waveform
# Shape of the source time course (the same Gaussian for every patch source, scaled
# by the vertex area), placed below the simulated patch in the combined figure.
sfreq = mne.io.read_info(simulated_evoked_file)["sfreq"]
times_ms = np.arange(label_data.shape[1]) / sfreq * 1e3
waveform = label_data[0] / label_data[0].max()

fig, ax = plt.subplots(figsize=(0.725, 0.5), layout="constrained", dpi=300)
ax.plot(times_ms, waveform, color="C3")
# The instant shown in the source maps and the topomap.
# Same as the peak-time line in the butterfly plots (plot_evoked.py).
ax.axvline(peak_time * 1e3, color="black", linestyle="--", linewidth=0.8, zorder=10)
ax.set_xticks([0, 250, 500])
ax.set_yticks([])
ax.set_xlabel("Time (ms)")
ax.grid(False)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
save_fig(fig, f"pipeline_waveform_{subject}_patch{patch_idx}")
plt.show()

# %% Figure: source estimates, methods as rows and source spaces as columns
src_type_labels = {"full": "Full", "dipole": "Patch-dipole"}
# Patch-dipole panels: points at the dipoles on a grey surface.
dipole_point_size = 11  # pixels in the 1200 x 1200 render
dipole_surface_color = "#bfbfbf"  # light grey
# Space for the color bar (with its ticks and label) and the column titles, inches.
colorbar_width = 1
title_height = 0.25

# Full and patch-dipole share the color limits within each method.
clims = {
    method: (
        0.0,
        float(max(np.nanmax(estimate_values[method, t]) for t in src_types)),
    )
    for method in methods
}
keys = [(method, src_type) for method in methods for src_type in src_types]
images = dict(
    zip(
        keys,
        crop_white(
            [
                render_inflated(
                    estimate_values[key],
                    inverse_cerebellum_subsampling,
                    clims[key[0]],
                )
                if key[1] == "full"
                else render_inflated(
                    np.zeros(n_sparse),
                    inverse_cerebellum_subsampling,
                    clims[key[0]],
                    point_values=estimate_values[key],
                )
                for key in keys
            ]
        ),
    )
)

# Size the figure to the images so that no space is wasted: the image columns fill
# the width left of the color bars, and the rows are as high as the images then are.
image_aspect = images[keys[0]].shape[1] / images[keys[0]].shape[0]
image_width = (TEXTWIDTH_IN - colorbar_width) / len(src_types)
fig, axes = plt.subplots(
    len(methods),
    len(src_types),
    figsize=(TEXTWIDTH_IN, len(methods) * image_width / image_aspect + title_height),
    layout="constrained",
    dpi=300,
)
fig.get_layout_engine().set(w_pad=0, h_pad=0, wspace=0, hspace=0)  # pyright: ignore[reportCallIssue, reportOptionalMemberAccess]
for row, method in enumerate(methods):
    for col, src_type in enumerate(src_types):
        axes[row, col].imshow(images[method, src_type])
        axes[row, col].axis("off")
        if row == 0:
            axes[row, col].set_title(src_type_labels[src_type])
    colorbar = fig.colorbar(
        ScalarMappable(norm=Normalize(*clims[method]), cmap=cmap),
        ax=axes[row, :],
        label=method,
        shrink=1,
        pad=0.01,
    )
    # A few round ticks (steps of 1, 2 or 5 times a power of ten), e.g. 0, 5, 10, 15.
    colorbar.locator = MaxNLocator(nbins=4, steps=[1, 2, 5, 10])
save_fig(fig, f"pipeline_estimates_{subject}_patch{patch_idx}")
plt.show()

# %%
