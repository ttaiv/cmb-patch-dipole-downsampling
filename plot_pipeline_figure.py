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

import helpers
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
patch_idx = 714

src_types = ("full", "dipole")
src_type_labels = {"full": "Full", "dipole": "Patch-dipole"}
cmap = "Reds"
outline_color = "black"

# PNGs and PDFs go to their own subdirectories.
for extension in ("png", "pdf"):
    (pipeline_figure_plots_dir / extension).mkdir(parents=True, exist_ok=True)

set_plot_style()


def save_fig(fig: Figure, name: str) -> None:
    """Save a figure as PNG and PDF to the png and pdf subdirectories of the pipeline
    figure directory. Existing files are not overwritten."""
    for extension in ("png", "pdf"):
        fname = pipeline_figure_plots_dir / extension / f"{name}.{extension}"
        if fname.exists() and not overwrite:
            print(f"Not overwriting existing {fname}")
            continue
        fig.savefig(fname, dpi=300, bbox_inches="tight")
        print(f"Saved {fname}")


def crop_white(image: np.ndarray, margin: int = 5) -> np.ndarray:
    """Crop the white background around a screenshot, keeping a margin (pixels)."""
    rows, cols = np.nonzero((image[..., :3] < 250).any(axis=-1))
    return image[
        max(rows.min() - margin, 0) : rows.max() + margin + 1,
        max(cols.min() - margin, 0) : cols.max() + margin + 1,
    ]


# %% Load data
with open(cmb_dir / "data" / "cerebellum_geo", "rb") as f:
    cerebellum_geo = pickle.load(f)

# Simulated patch, its vertices index the simulation (dense) cerebellar mesh.
label: mne.Label = joblib.load(simulation_patches_file)[patch_idx]
# CMB patches of the inverse (sparse) mesh, which define the patch-dipole sources.
cmb_labels = helpers.get_subsampled_cerebellum_labels(
    cerebellum_geo,
    subsampling=inverse_cerebellum_subsampling,
    set_hemi_cerebellum=False,
)

# Source spaces as used in the forward solutions (after mindist dropped sources), so
# that vertno matches the rows of the simulated data and the source estimates. Only
# the source spaces are read, not the gain matrices.
src_simulation = mne.read_source_spaces(forward_3_layer_file, verbose="error")
src_estimate = {
    "full": mne.read_source_spaces(forward_1_layer_file, verbose="error"),
    "dipole": mne.read_source_spaces(forward_dipole_file, verbose="error"),
}

evoked = mne.read_evokeds(simulated_evoked_file, condition=patch_idx)
assert isinstance(evoked, mne.Evoked)
peak_sample = evoked.time_as_index(peak_time)[0]

# Source estimates, cropped to the peak time in source_estimate.py.
estimates: dict[tuple[str, str], mne.SourceEstimate] = {}
for method in methods:
    for src_type in src_types:
        estimate = mne.read_source_estimate(
            get_source_estimate_file(method, src_type, patch_idx)
        )
        assert isinstance(estimate, mne.SourceEstimate)
        estimates[method, src_type] = estimate

# %% Ground truth at the peak on the dense mesh
# The saved patch data has one row per patch source, in source (vertno) order.
label_data = np.load(simulated_stc_dir / f"patch_{patch_idx}.npy")
_, label_mask = helpers.cerebellum_label_to_forward_indices(
    label, src_simulation, cerebellum_idx=1
)
gt_sources = np.zeros(src_simulation[1]["nuse"])
gt_sources[label_mask] = label_data[:, peak_sample]
gt_surface = cmb.visualization.morph_cerebellum_data(
    gt_sources * 1e9,  # nAm
    src_simulation[1],  # pyright: ignore[reportArgumentType]
    cerebellum_geo,
    simulation_cerebellum_subsampling,
)

# %% Source estimates on the sparse mesh
# Each patch-dipole value is shown on the whole CMB patch whose dipole it is. A
# dipole's vertex is within its patch (position-restricted fit), so look the patch up
# from the vertex; this avoids the patch order vs. source order pitfall. Patches
# whose dipole mindist dropped stay NaN.
n_sparse_vertices = len(
    cerebellum_geo["dw_data"][f"{inverse_cerebellum_subsampling}_verts"]
)
vertex_to_cmb_patch = np.full(n_sparse_vertices, -1)
for cmb_patch_idx, cmb_label in enumerate(cmb_labels):
    vertex_to_cmb_patch[cmb_label.vertices] = cmb_patch_idx


def estimate_to_surface(estimate: mne.SourceEstimate, src_type: str) -> np.ndarray:
    """Cerebellar values of a single-time-point estimate on the sparse mesh."""
    src = src_estimate[src_type]
    assert estimate.data is not None
    cerebellum_data = estimate.data[src[0]["nuse"] :, 0]
    if src_type == "full":
        return cmb.visualization.morph_cerebellum_data(
            cerebellum_data,
            src[1],  # pyright: ignore[reportArgumentType]
            cerebellum_geo,
            inverse_cerebellum_subsampling,
        )
    dipole_patches = vertex_to_cmb_patch[src[1]["vertno"]]
    assert np.all(dipole_patches >= 0), "A dipole is outside every CMB patch"
    assert len(np.unique(dipole_patches)) == len(dipole_patches)
    surface = np.full(n_sparse_vertices, np.nan)
    for cmb_patch_idx, value in zip(dipole_patches, cerebellum_data):
        surface[cmb_labels[cmb_patch_idx].vertices] = value
    return surface


estimate_surfaces = {
    key: estimate_to_surface(estimate, key[1]) for key, estimate in estimates.items()
}

# Only the cerebellum is drawn, so report where each global peak is.
for (method, src_type), estimate in estimates.items():
    peak_row, _ = estimate.get_peak(mode="abs", vert_as_index=True)
    space = "cortex" if peak_row < len(estimate.vertices[0]) else "cerebellum"
    print(f"{method}, {src_type}: global peak in {space}")

# %% Render the inflated cerebellum panels off-screen
# Outline of the simulated patch on the inflated dense mesh. The dense and sparse
# inflated meshes are in the same atlas frame, so it fits the sparse panels too.
inflated_dense = pv.PolyData.from_regular_faces(
    cerebellum_geo["verts_inflated_fs"][
        cerebellum_geo["dw_data"][simulation_cerebellum_subsampling]
    ],
    cerebellum_geo["dw_data"][f"{simulation_cerebellum_subsampling}_tris"],
)
patch_outline = (
    inflated_dense.extract_points(label.vertices, adjacent_cells=False)
    .extract_surface(algorithm="dataset_surface")
    .extract_feature_edges(
        boundary_edges=True,
        feature_edges=False,
        manifold_edges=False,
        non_manifold_edges=False,
    )
)


def render_inflated(
    surface_data: np.ndarray, subsampling: str, clim: tuple[float, float]
) -> np.ndarray:
    """Posterior view of data on the inflated cerebellum with the patch outline."""
    plotter = cmb.visualization.plot_inflated(
        cerebellum_geo,
        surface_data,
        subsampling=subsampling,  # pyright: ignore[reportArgumentType]
        cmap=cmap,
        clim=clim,
        show=False,
        offscreen=True,
    )
    plotter.add_mesh(
        patch_outline, color=outline_color, line_width=3, render_lines_as_tubes=True
    )
    # The inflated atlas mesh is rotated relative to the MRI frame: view it from -z
    # with y up for a posterior view (as in plot_dipole_fit_results.py).
    center = np.array(plotter.center)
    plotter.camera.focal_point = center
    plotter.camera.position = center + (0, 0, -1)
    plotter.camera.up = (0, 1, 0)
    plotter.reset_camera()  # pyright: ignore[reportCallIssue]  # stubs miss self
    plotter.set_background("white")  # pyright: ignore[reportArgumentType]
    plotter.remove_scalar_bar()  # pyright: ignore[reportCallIssue]
    image = plotter.screenshot(None, return_img=True)
    assert image is not None
    plotter.close()
    return crop_white(image)


gt_clim = (0.0, float(np.nanmax(gt_surface)))
gt_image = render_inflated(gt_surface, simulation_cerebellum_subsampling, gt_clim)

# Full and patch-dipole share the color limits within each method.
estimate_clims = {
    method: (
        0.0,
        float(max(np.nanmax(estimate_surfaces[method, t]) for t in src_types)),
    )
    for method in methods
}
estimate_images = {
    (method, src_type): render_inflated(
        estimate_surfaces[method, src_type],
        inverse_cerebellum_subsampling,
        estimate_clims[method],
    )
    for method in methods
    for src_type in src_types
}

# %% Figure
evoked_mag = evoked.copy().pick("mag")
mag_data = evoked_mag.data * 1e15  # fT
mosaic: list = [
    ["gt", "mag", "topomap"],
    ["gt", "grad", "topomap"],
    *[
        [f"{method}_{src_type}" for src_type in src_types] + [f"{method}_cbar"]
        for method in methods
    ],
]
fig, axes = plt.subplot_mosaic(
    mosaic,
    figsize=(TEXTWIDTH_IN, TEXTWIDTH_IN * 1.2),
    layout="constrained",
    dpi=300,
    width_ratios=[1, 1, 0.8],
    height_ratios=[0.6, 0.6, 1, 1],
)

# (a) Ground truth
axes["gt"].imshow(gt_image)
axes["gt"].axis("off")
axes["gt"].set_title("Simulated source")
fig.colorbar(
    ScalarMappable(norm=Normalize(*gt_clim), cmap=cmap),
    ax=axes["gt"],
    label="Dipole moment (nAm)",
    location="bottom",
    shrink=0.8,
)

# (b) Simulated MEG with noise, magnetometers and gradiometers. evoked.plot fills
# the axes in its channel type order, gradiometers first.
evoked.plot(
    picks="meg",
    axes=[axes["grad"], axes["mag"]],
    spatial_colors=True,
    time_unit="ms",
    titles={"mag": "Magnetometers", "grad": "Gradiometers"},
    show=False,
)
for name in ("mag", "grad"):
    axes[name].axvline(peak_time * 1e3, color="black", linestyle="--", linewidth=0.8)
    # Drop the "N_ave" annotation, which overlaps the title.
    for text in axes[name].texts:
        if "ave" in text.get_text():
            text.remove()
# The panels share the time axis, so label it only below the lower one.
axes["mag"].set_xlabel("")

# (c) Magnetometer topography at the peak
peak_mag = mag_data[:, peak_sample]
topomap_lim = float(np.abs(peak_mag).max())
topomap_image, _ = mne.viz.plot_topomap(
    peak_mag,
    evoked_mag.info,
    axes=axes["topomap"],
    cmap="RdBu_r",
    vlim=(-topomap_lim, topomap_lim),
    show=False,
)
axes["topomap"].set_title(f"{peak_time * 1e3:.0f} ms")
fig.colorbar(
    topomap_image, ax=axes["topomap"], label="fT", location="bottom", shrink=0.8
)

# (d) Source estimates: methods as rows, source spaces as columns
for method in methods:
    for src_type in src_types:
        ax = axes[f"{method}_{src_type}"]
        ax.imshow(estimate_images[method, src_type])
        ax.axis("off")
        if method == methods[0]:
            ax.set_title(src_type_labels[src_type])
    axes[f"{method}_cbar"].axis("off")
    fig.colorbar(
        ScalarMappable(norm=Normalize(*estimate_clims[method]), cmap=cmap),
        ax=axes[f"{method}_cbar"],
        label=method,
        location="left",
        fraction=0.15,
        shrink=0.8,
    )

# Panel letters at the top left, left of the y axis label in panel b.
letter_x = {"gt": -0.05, "mag": -0.4, "topomap": -0.05, mosaic[2][0]: -0.05}
for letter, (name, x) in zip("abcd", letter_x.items()):
    axes[name].text(x, 1.05, letter, transform=axes[name].transAxes, fontweight="bold")

save_fig(fig, f"pipeline_{subject}_patch{patch_idx}")
plt.show()

# %%
