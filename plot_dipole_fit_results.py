# %% Imports
import pickle

import cmb
import joblib
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm, Normalize
from matplotlib.figure import Figure
from matplotlib.ticker import LogLocator, NullLocator

import dipole
import helpers
from config import (
    TEXTWIDTH_IN,
    cmb_dir,
    dipole_fit_df_file,
    dipole_fit_plots_dir,
    get_dipole_fit_results_file,
    inverse_cerebellum_subsampling,
    inverse_src_file,
    overwrite,
    set_plot_style,
    subject_labels,
    subjects_file,
)

# %% Settings
# Fits are shown as the unexplained variance (1 − GOF, as a fraction): the GOF of most
# patches is within 0.001 of 1, but a few go down to ~0.2, so it is plotted on a log
# scale.
unexplained_label = "1 − GOF"  # U+2212 minus sign
unexplained_cmap = "viridis"
# Color limits of the surface plot, covering the patch medians (~1.2e-5 to ~0.13) so
# that nothing is clipped.
unexplained_clim = (1e-5, 1)
# Reference levels marked in both plots: GOF 0.99 and 0.95.
reference_unexplained = (0.01, 0.05)

# PNGs and PDFs go to their own subdirectories.
for extension in ("png", "pdf"):
    (dipole_fit_plots_dir / extension).mkdir(parents=True, exist_ok=True)

set_plot_style()
pd.set_option("display.width", 110)  # characters per line before wrapping


def save_fig(fig: Figure, name: str) -> None:
    """Save a figure as PNG and PDF to the png and pdf subdirectories of the dipole
    fit plots directory. Existing files are not overwritten."""
    for extension in ("png", "pdf"):
        fname = dipole_fit_plots_dir / extension / f"{name}.{extension}"
        if fname.exists() and not overwrite:
            print(f"Not overwriting existing {fname}")
            continue
        fig.savefig(fname, dpi=300, bbox_inches="tight")
        print(f"Saved {fname}")


# %% Make the dataframe of the dipole fits of all subjects, or load an existing one
# One row per subject and CMB patch. The patches (and their order) are the same for
# every subject, so patch_idx corresponds across subjects. The saved dataframe is a
# cache of the per-subject fit files: it is remade when overwrite is set, when its
# subjects differ from subjects.txt or when a fit file is newer than it.
all_subjects = subjects_file.read_text().split()
fit_files = [get_dipole_fit_results_file(subject) for subject in all_subjects]
fit_df = None
if dipole_fit_df_file.exists() and not overwrite:
    cached_df = pd.read_parquet(dipole_fit_df_file)
    df_mtime = dipole_fit_df_file.stat().st_mtime
    newer_fits = [f.name for f in fit_files if f.stat().st_mtime > df_mtime]
    if set(cached_df["subject"]) != set(all_subjects):
        print(f"Subjects of {dipole_fit_df_file} differ from {subjects_file}, remaking")
    elif newer_fits:
        print(f"Fit files newer than {dipole_fit_df_file}: {newer_fits}, remaking")
    else:
        fit_df = cached_df
        print(f"Loaded {dipole_fit_df_file}")
if fit_df is None:
    rows = []
    for subject in all_subjects:
        # Each subject's results also hold the patch sources and measurements (a few
        # hundred MB), so load one subject at a time.
        fit_results: list[dipole.PosRestrictedDipoleFitResult] = joblib.load(
            get_dipole_fit_results_file(subject)
        )
        for patch_idx, result in enumerate(fit_results):
            pos = result.dipole_pos
            moment = result.dipole_moment
            rows.append(
                {
                    "subject": subject,
                    "patch_idx": patch_idx,
                    "dipole_cerebellum_idx": int(result.dipole_cerebellum_idx),
                    "pos_x": pos[0],  # m, head coordinates
                    "pos_y": pos[1],
                    "pos_z": pos[2],
                    "moment_x": moment[0],  # Am
                    "moment_y": moment[1],
                    "moment_z": moment[2],
                    "moment_norm": np.linalg.norm(moment),
                    "gof": float(result.dipole_gof),  # %
                }
            )
        del fit_results
        print(f"Read {subject}")
    fit_df = pd.DataFrame(rows)
    fit_df.to_parquet(dipole_fit_df_file, index=False)
    print(f"Saved {len(fit_df)} rows to {dipole_fit_df_file}")

# %% Subjects and unexplained variance
subjects = sorted(fit_df["subject"].unique())
print(f"{len(subjects)} subjects, {fit_df['patch_idx'].nunique()} patches each")
# The dipole fits store the GOF in percent.
fit_df["unexplained"] = 1 - fit_df["gof"] / 100

# %% Basic statistics
pd.set_option("display.float_format", "{:.3g}".format)
print(f"{unexplained_label}, all subjects and patches:")
print(fit_df["unexplained"].describe())

print(f"{unexplained_label} per subject:")
print(
    fit_df.groupby("subject")["unexplained"].agg(
        median="median",
        mean="mean",
        max="max",
        p95=lambda unexplained: unexplained.quantile(0.95),
        n_above_005=lambda unexplained: (unexplained > 0.05).sum(),  # GOF < 0.95
        n_above_010=lambda unexplained: (unexplained > 0.1).sum(),  # GOF < 0.9
    )
)

patch_unexplained = pd.DataFrame(
    fit_df.groupby("patch_idx")["unexplained"].agg(["median", "min", "max"])
)
print(f"{unexplained_label}: median over subjects per patch:")
print(patch_unexplained["median"].describe())
print("Patches with the highest median over subjects:")
print(patch_unexplained.sort_values("median", ascending=False).head(10))

# %% Plot: unexplained variance distribution per subject
# see what
# %%
fig, ax = plt.subplots(
    figsize=(TEXTWIDTH_IN, TEXTWIDTH_IN / 2), layout="constrained", dpi=300
)
sns.stripplot(
    data=fit_df,
    x="subject",
    y="unexplained",
    order=subjects,
    color="0.5",
    size=1.3,
    alpha=0.8,
    jitter=0.3,
    ax=ax,
)
sns.boxplot(
    data=fit_df,
    x="subject",
    y="unexplained",
    order=subjects,
    color="0.2",  # dark grey
    fill=False,
    width=0.6,
    showfliers=False,  # every patch is already shown as a point
    log_scale=True,
    ax=ax,
)
for unexplained in reference_unexplained:
    ax.axhline(unexplained, color="black", linestyle="--", linewidth=0.8)
    ax.text(
        len(subjects) - 0.5,
        unexplained,
        f" GOF {1 - unexplained:.2f}",
        va="center",
        fontsize="small",
    )
ax.set_xlabel("")
ax.set_xticks(
    np.arange(len(subjects)), [subject_labels[subject] for subject in subjects]
)
ax.set_ylabel(unexplained_label)
# Minor ticks at 2–9 × each power of ten, with light grid lines (the seaborn style
# hides the tick marks).
ax.yaxis.set_minor_locator(LogLocator(subs=range(2, 10)))
ax.tick_params(axis="y", which="both", left=True)
ax.grid(axis="y", which="minor", color="0.92", linewidth=0.5)
sns.despine(ax=ax)  # no top and right frame lines
# ax.set_title(f"Patch-dipole fits ({fit_df['patch_idx'].nunique()} patches)")
save_fig(fig, "unexplained_variance_by_subject")
plt.show()

# %% Prepare data: median over subjects per patch on the sparse cerebellar mesh
# Every subject's sparse mesh has the vertex numbering of the sparse atlas mesh, and
# the label vertices index it. Vertices outside every patch are NaN.
with open(cmb_dir / "data" / "cerebellum_geo", "rb") as f:
    cerebellum_geo = pickle.load(f)

cerebellum_labels = helpers.get_subsampled_cerebellum_labels(
    cerebellum_geo,
    subsampling=inverse_cerebellum_subsampling,
    set_hemi_cerebellum=False,
)
n_vertices = len(cerebellum_geo["dw_data"][f"{inverse_cerebellum_subsampling}_verts"])
vertex_unexplained = np.full(n_vertices, np.nan)
for patch_idx, label in enumerate(cerebellum_labels):
    vertex_unexplained[label.vertices] = patch_unexplained.loc[patch_idx, "median"]
# The cmb 3D plots only take linear color limits, so all panels plot log10 of the
# data with linear limits; the color bar shows the same colors on a log scale.
vertex_log_unexplained = np.log10(vertex_unexplained)
log_clim = (np.log10(unexplained_clim[0]), np.log10(unexplained_clim[1]))

# %%
# Font size (points) of the lobule labels on the flatmap (cmb draws them at 8).
lobule_label_fontsize = 7
def draw_flatmap(ax: Axes, data: np.ndarray, cmap: str, norm: Normalize) -> None:
    """Draw per-vertex data of the sparse cerebellum on the flatmap in ax.

    Same drawing as cmb.visualization.plot_flatmap, which always makes its own figure.
    Uses private cmb functions, so this may break with a new cmb version.
    """
    for outline in cerebellum_geo["flatmap_outlines"]:
        # Minus x plots the left hemisphere on the left, as in cmb.
        ax.plot(-outline[:, 0], outline[:, 1], linestyle="--", linewidth=0.4, c="k")
    for region_key in cerebellum_geo["flatmap_inds"]:
        triangulation, region_vertices = (
            cmb.visualization._build_flatmap_region_triangulation(
                cerebellum_geo, region_key, inverse_cerebellum_subsampling
            )
        )
        ax.tripcolor(
            triangulation,
            data[region_vertices],
            cmap=cmap,
            norm=norm,
            shading="gouraud",
            rasterized=True,  # vector triangles would make the PDF large
        )
    cmb.visualization._draw_anatomical_annotations(ax)
    # Smaller lobule labels; the bold "Left" and "Right" keep their size.
    for text in ax.texts:
        if text.get_fontweight() != "bold":
            text.set_fontsize(lobule_label_fontsize)
    ax.set_aspect("equal")
    ax.axis("off")


# %% Plot: median unexplained variance per patch on the flatmap, folded and inflated
# surface
# The 3D views are rendered off-screen and shown as images next to the flatmap. The
# folded mesh is the sparse cerebellar source space of the config subject
# (config.subject).
cb_src: dict = mne.read_source_spaces(inverse_src_file)[1]  # pyright: ignore[reportAssignmentType]
plotters = {
    "folded": cmb.visualization.plot_normal(
        src_cerebellum=cb_src,
        cerebellum_data=vertex_log_unexplained,
        cmap=unexplained_cmap,
        clim=log_clim,
        show=False,
        offscreen=True,
    ),
    "inflated": cmb.visualization.plot_inflated(
        cerebellum_geo,
        vertex_log_unexplained,
        subsampling=inverse_cerebellum_subsampling,
        cmap=unexplained_cmap,
        clim=log_clim,
        show=False,
        offscreen=True,
    ),
}
# The inflated atlas mesh is rotated relative to the folded mesh (MRI frame): x is
# flipped and y and z are swapped. cmb views both from -y with z up, so view the
# inflated mesh from the matching direction, -z with y up (posterior view).
inflated_plotter = plotters["inflated"]
center = np.array(inflated_plotter.center)
inflated_plotter.camera.focal_point = center
inflated_plotter.camera.position = center + (0, 0, -1)
inflated_plotter.camera.up = (0, 1, 0)
inflated_plotter.reset_camera()  # pyright: ignore[reportCallIssue]  # stubs miss self


def crop_white(image: np.ndarray, margin: int = 5) -> np.ndarray:
    """Crop the white background around a screenshot, keeping a margin (pixels)."""
    rows, cols = np.nonzero((image[..., :3] < 250).any(axis=-1))
    return image[
        max(rows.min() - margin, 0) : rows.max() + margin + 1,
        max(cols.min() - margin, 0) : cols.max() + margin + 1,
    ]


screenshots = []
for plotter in plotters.values():
    plotter.set_background("white")  # pyright: ignore[reportArgumentType]
    # pyright: ignore below: the pyvista stubs miss self on these methods.
    plotter.remove_scalar_bar()  # pyright: ignore[reportCallIssue]  # one matplotlib color bar for all panels
    image = plotter.screenshot(None, return_img=True)
    assert image is not None
    screenshots.append(crop_white(image))
    plotter.close()

log_norm = Normalize(*log_clim)
# Draw the flatmap first to get its extent, then size the panels by their aspect
# ratios (width / height) so that they have the same height and no empty margins.
flatmap_fig, flatmap_ax = plt.subplots()
draw_flatmap(flatmap_ax, vertex_log_unexplained, unexplained_cmap, log_norm)
x_min, x_max = flatmap_ax.get_xlim()
y_min, y_max = flatmap_ax.get_ylim()
plt.close(flatmap_fig)
flatmap_aspect = (x_max - x_min) / (y_max - y_min)
# The 3D views are stacked on the right, each view_scale × half the height of the
# flatmap (less than 1 leaves more of the width to the flatmap); the right column is
# as wide as the wider of them. Empty rows above and below take the rest of the
# height, so the views stay together, centered vertically.
view_scale = 0.75
view_aspect = max(image.shape[1] / image.shape[0] for image in screenshots)
view_width_ratio = view_scale * view_aspect / 2
# The figure is as wide as the thesis text. Its height lets the panels fill the width
# left of the color bar and its labels (about colorbar_width inches).
colorbar_width = 1.0  # inches
height = (TEXTWIDTH_IN - colorbar_width) / (flatmap_aspect + view_width_ratio)
fig, axes = plt.subplot_mosaic(
    [
        ["flatmap", "."],
        ["flatmap", "folded"],
        ["flatmap", "inflated"],
        ["flatmap", "."],
    ],
    figsize=(TEXTWIDTH_IN, height),
    layout="constrained",
    dpi=300,
    width_ratios=[flatmap_aspect, view_width_ratio],
    height_ratios=[1 - view_scale, view_scale, view_scale, 1 - view_scale],
)
fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.01, hspace=0.01)  # pyright: ignore[reportCallIssue, reportOptionalMemberAccess]
draw_flatmap(axes["flatmap"], vertex_log_unexplained, unexplained_cmap, log_norm)
for name, image in zip(["folded", "inflated"], screenshots):
    axes[name].imshow(image)
    axes[name].axis("off")
colorbar = fig.colorbar(
    ScalarMappable(norm=LogNorm(*unexplained_clim), cmap=unexplained_cmap),
    ax=list(axes.values()),
    label=unexplained_label,
    shrink=0.8,
    pad=0.01,
)
# Reference levels as lines across the color bar, labeled on its left side.
for unexplained in reference_unexplained:
    colorbar.ax.axhline(unexplained, color="black", linestyle="--", linewidth=0.8)
reference_axis = colorbar.ax.secondary_yaxis("left")
reference_axis.set_yticks(
    reference_unexplained,
    [f"GOF {1 - unexplained:.2f}" for unexplained in reference_unexplained],
)
reference_axis.tick_params(length=3, labelsize="small")
reference_axis.yaxis.set_minor_locator(NullLocator())
save_fig(fig, "unexplained_variance_patch_median_surface")
plt.show()

# %%
