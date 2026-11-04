# %% Imports
import os
import pickle

import cmb
import joblib
import matplotlib
import mne
import numpy as np
import pandas as pd

import dipole
import helpers
from config import (
    cmb_dir,
    dipole_fit_df_file,
    dipole_fit_plots_dir,
    excluded_subjects,
    get_dipole_fit_results_file,
    inverse_cerebellum_subsampling,
    inverse_src_file,
    overwrite,
    subjects_file,
)

# Interactive windows unless a backend is set (e.g. MPLBACKEND=Agg for headless runs).
if "MPLBACKEND" not in os.environ:
    matplotlib.use("qtagg")

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.ticker import LogLocator

# VTK renders through X11, so Qt must use xcb on Wayland too.
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

# %% Settings
gof_label = "Goodness of fit (%)"
gof_cmap = "viridis"

# PNGs and PDFs go to their own subdirectories.
for extension in ("png", "pdf"):
    (dipole_fit_plots_dir / extension).mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 110)  # characters per line before wrapping
sns.set_theme(style="whitegrid")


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
# every subject, so patch_idx corresponds across subjects.
if dipole_fit_df_file.exists() and not overwrite:
    fit_df = pd.read_parquet(dipole_fit_df_file)
    print(f"Loaded {dipole_fit_df_file}")
else:
    rows = []
    for subject in subjects_file.read_text().split():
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

# %% Leave out the excluded subjects
excluded = sorted(set(fit_df["subject"]) & set(excluded_subjects))
fit_df = pd.DataFrame(fit_df[~fit_df["subject"].isin(excluded)])
subjects = sorted(fit_df["subject"].unique())
print(f"Excluded subjects: {excluded}")
print(f"{len(subjects)} subjects, {fit_df['patch_idx'].nunique()} patches each")

# %% Basic statistics
print(f"{gof_label}, all subjects and patches:")
print(fit_df["gof"].describe().round(2))

print(f"{gof_label} per subject:")
print(
    fit_df.groupby("subject")["gof"]
    .agg(
        median="median",
        mean="mean",
        min="min",
        p5=lambda gof: gof.quantile(0.05),
        n_below_95=lambda gof: (gof < 95).sum(),
        n_below_90=lambda gof: (gof < 90).sum(),
    )
    .round(2)
)

patch_gof = pd.DataFrame(
    fit_df.groupby("patch_idx")["gof"].agg(["median", "min", "max"])
)
print(f"{gof_label}: median over subjects per patch:")
print(patch_gof["median"].describe().round(2))
print("Patches with the lowest median over subjects:")
print(patch_gof.sort_values("median").head(10).round(2))

# %% Plot: goodness of fit distribution per subject
# Unexplained variance (1 − GOF, as a fraction) on a log axis: the GOF of most
# patches is within 0.001 of 1, but a few go down to ~0.2, which squeezes a linear
# GOF axis.
fit_df["unexplained"] = 1 - fit_df["gof"] / 100
fig, ax = plt.subplots(figsize=(10, 5))
sns.stripplot(
    data=fit_df,
    x="subject",
    y="unexplained",
    order=subjects,
    color="0.5",
    size=1.5,
    alpha=0.4,
    jitter=0.3,
    ax=ax,
)
sns.boxplot(
    data=fit_df,
    x="subject",
    y="unexplained",
    order=subjects,
    color="#4C72B0",
    fill=False,
    width=0.6,
    linewidth=1.5,
    showfliers=False,  # every patch is already shown as a point
    log_scale=True,
    ax=ax,
)
# Reference lines at GOF 0.99 and 0.95.
for unexplained in (0.01, 0.05):
    ax.axhline(unexplained, color="black", linestyle="--", linewidth=0.8)
    ax.text(
        len(subjects) - 0.5,
        unexplained,
        f" GOF {1 - unexplained:.2f}",
        va="center",
        fontsize=9,
    )
ax.set_xlabel("")
ax.set_ylabel("Unexplained variance, 1 − GOF")
# Minor ticks at 2–9 × each power of ten, with light grid lines (the seaborn style
# hides the tick marks).
ax.yaxis.set_minor_locator(LogLocator(subs=range(2, 10)))
ax.tick_params(axis="y", which="both", left=True)
ax.grid(axis="y", which="minor", color="0.92", linewidth=0.5)
ax.set_title(f"Patch-dipole fits ({fit_df['patch_idx'].nunique()} patches)")
ax.tick_params(axis="x", rotation=45)
fig.tight_layout()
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
vertex_gof = np.full(n_vertices, np.nan)
for patch_idx, label in enumerate(cerebellum_labels):
    vertex_gof[label.vertices] = patch_gof.loc[patch_idx, "median"]

# Lower limit at the 5th percentile of the patch medians so that the few worst
# patches do not wash out the colors.
gof_clim = (float(np.floor(patch_gof["median"].quantile(0.05))), 100.0)
print(f"Color limits: {gof_clim}")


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
    ax.set_aspect("equal")
    ax.axis("off")


# %% Plot: median goodness of fit per patch on the flatmap, folded and inflated surface
# The 3D views are rendered off-screen and shown as images next to the flatmap. The
# folded mesh is the sparse cerebellar source space of the config subject
# (config.subject).
cb_src: dict = mne.read_source_spaces(inverse_src_file)[1]  # pyright: ignore[reportAssignmentType]
plotters = {
    "folded": cmb.visualization.plot_normal(
        src_cerebellum=cb_src,
        cerebellum_data=vertex_gof,
        cmap=gof_cmap,
        clim=gof_clim,
        show=False,
        offscreen=True,
    ),
    "inflated": cmb.visualization.plot_inflated(
        cerebellum_geo,
        vertex_gof,
        subsampling=inverse_cerebellum_subsampling,
        cmap=gof_cmap,
        clim=gof_clim,
        show=False,
        offscreen=True,
    ),
}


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

norm = Normalize(*gof_clim)
# Draw the flatmap first to get its extent, then size the panels by their aspect
# ratios (width / height) so that they have the same height and no empty margins.
flatmap_fig, flatmap_ax = plt.subplots()
draw_flatmap(flatmap_ax, vertex_gof, gof_cmap, norm)
x_min, x_max = flatmap_ax.get_xlim()
y_min, y_max = flatmap_ax.get_ylim()
plt.close(flatmap_fig)
aspects = [(x_max - x_min) / (y_max - y_min)] + [
    image.shape[1] / image.shape[0] for image in screenshots
]
height = 4  # inches
fig, axes = plt.subplots(
    1,
    3,
    figsize=(height * sum(aspects) + 1, height),
    layout="constrained",
    width_ratios=aspects,
)
fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.01)  # pyright: ignore[reportCallIssue, reportOptionalMemberAccess]
draw_flatmap(axes[0], vertex_gof, gof_cmap, norm)
for ax, image in zip(axes[1:], screenshots):
    ax.imshow(image)
    ax.axis("off")
fig.colorbar(
    ScalarMappable(norm=norm, cmap=gof_cmap),
    ax=axes,
    label=f"{gof_label}, median over {len(subjects)} subjects",
    shrink=0.8,
    pad=0.01,
    extend="min",
)
save_fig(fig, "gof_patch_median_surface")
plt.show()

# %%
