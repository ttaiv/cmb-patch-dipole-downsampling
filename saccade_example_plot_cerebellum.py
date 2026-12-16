# %% Imports.
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
import pyvista as pv
import pyvistaqt as pvqt
from matplotlib import font_manager
from vtkmodules.vtkCommonCore import VTK_FONT_FILE

from config import set_plot_style
from helpers import get_plot_data_from_stc

set_plot_style()
# Font file of the matplotlib font (set_plot_style), so that the text in the 3D views
# has the same font family as in the other plots (VTK has no font lookup by name).
font_file = font_manager.findfont(
    font_manager.FontProperties(family=plt.rcParams["font.family"])
)

# %% Set input data.
subject = "pilot01"
cerebellum_subsampling = "dense"
time = 0.13  # s
method = "dSPM"
cmap = "Reds"
clim = (6, 20)

data_dir = Path.cwd() / "data"
cmb_dir = Path("/path/to/cmb_data")
# Source estimates and the forwards whose source spaces they are on, by source space.
stc_fnames = {
    "dipole": data_dir / f"{subject}_patch_dipole_stc.h5",
    "full": data_dir / f"{subject}_stc.h5",
}
fwd_fnames = {
    "dipole": data_dir / f"{subject}_patch_dipole_fwd.fif",
    "full": data_dir / f"{subject}_fwd.fif",
}
src_type_labels = {"dipole": "Patch-dipole", "full": "Full"}

with open(cmb_dir / "data" / "cerebellum_geo", "rb") as f:
    cb_data = pickle.load(f)

# %% Get the plotted values on the cerebellum mesh.
# Only the source spaces are needed, so don't read the (large) forward solutions.
cerebellum_srcs: dict[str, dict] = {}
cerebellum_data: dict[str, np.ndarray] = {}
for src_type in src_type_labels:
    stc = mne.read_source_estimate(stc_fnames[src_type], subject=subject)
    assert isinstance(stc, mne.SourceEstimate)
    src = mne.read_source_spaces(fwd_fnames[src_type])
    cerebellum_srcs[src_type] = src[1]  # pyright: ignore[reportArgumentType]
    # Take absolute value of activation before interpolating it onto the mesh, so
    # that opposite-signed neighbouring sources don't cancel out in the interpolation.
    _, cerebellum_data[src_type] = get_plot_data_from_stc(
        stc=abs(stc),
        fwd_src=src,
        time=time,
        cerebellum_geo=cb_data,
        cerebellum_subsampling=cerebellum_subsampling,
        cerebellum_idx=1,
    )

# %% Normal (folded) and inflated cerebellum meshes in the same frame.
# Both source spaces are on the same subject mesh. Every subject's dense mesh has the
# CMB atlas topology, so the inflated atlas mesh has the same vertices and triangles
# and the same per-vertex data applies to it.
cb_src = cerebellum_srcs["full"]
folded_verts = cb_src["rr"] - cb_src["rr"].mean(axis=0)
# The inflated atlas mesh is rotated relative to the folded mesh (MRI frame): x is
# flipped and y and z are swapped. Rotate it to the folded frame and scale it to the
# same width so that one linked camera shows both from the same side.
inflated_to_folded = np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]])
inflated_verts = cb_data["verts_inflated_fs"][
    cb_data["dw_data"][cerebellum_subsampling]
]
inflated_verts = (inflated_verts - inflated_verts.mean(axis=0)) @ inflated_to_folded.T
inflated_verts *= np.ptp(folded_verts[:, 0]) / np.ptp(inflated_verts[:, 0])
surfaces = {
    "normal": (folded_verts, cb_src["tris"]),
    "inflated": (
        inflated_verts,
        cb_data["dw_data"][f"{cerebellum_subsampling}_tris"],
    ),
}
surface_labels = {"normal": "Normal", "inflated": "Inflated"}

# Color bar ticks as annotations, so that the clipped ends can be labeled "≤ 6" /
# "≥ 20" (VTK color bars have no extension arrows). An end is marked only if some
# plotted cerebellum value is beyond it.
all_values = np.concatenate(list(cerebellum_data.values()))
ticks = np.linspace(*clim, 3)
tick_labels = [f"{tick:g}" for tick in ticks]
if all_values.min() < clim[0]:
    tick_labels[0] = f"\u2264 {tick_labels[0]}"
if all_values.max() > clim[1]:
    tick_labels[-1] = f"\u2265 {tick_labels[-1]}"
annotations = dict(zip(ticks.tolist(), tick_labels))

# %% Plot: rows normal and inflated, columns patch-dipole and full, linked views.
# Columns: row titles, patch-dipole, full, color bar. The titles have their own column
# so that they don't cover the meshes, and the one color bar spans both rows.
mesh_cols = {"dipole": 1, "full": 2}
plotter = pvqt.BackgroundPlotter(
    shape=(2, 4),
    col_weights=[0.08, 1, 1, 0.3],
    groups=[(np.s_[:], 3)],
    window_size=(1500, 1000),
    border=False,
    title=f"{method} at {time * 1000:.0f} ms, cerebellum",
)
plotter.set_background("white")
for row, (surface, (verts, tris)) in enumerate(surfaces.items()):
    # Surfaces as row titles.
    plotter.subplot(row, 0)
    row_title = plotter.add_text(
        surface_labels[surface],
        position=(0.5, 0.5),
        viewport=True,
        font_size=20,
        color="black",
        font_file=font_file,
    )
    row_title.prop.orientation = 90
    row_title.prop.justification_horizontal = "center"
    row_title.prop.justification_vertical = "center"
    for src_type, col in mesh_cols.items():
        plotter.subplot(row, col)
        mesh = pv.PolyData.from_regular_faces(verts, tris)
        mesh.point_data["value"] = cerebellum_data[src_type]
        actor = plotter.add_mesh(
            mesh,
            scalars="value",
            cmap=cmap,
            clim=clim,
            show_scalar_bar=False,
            annotations=annotations,
        )
        # Source spaces as column titles on the top row.
        if row == 0:
            col_title = plotter.add_text(
                src_type_labels[src_type],
                position=(0.5, 0.95),
                viewport=True,
                font_size=20,
                color="black",
                font_file=font_file,
            )
            col_title.prop.justification_horizontal = "center"
            col_title.prop.justification_vertical = "top"

# One color bar (all meshes have the same color map and limits).
plotter.subplot(0, 3)
scalar_bar = plotter.add_scalar_bar(
    title=method,
    mapper=actor.mapper,  # pyright: ignore[reportPossiblyUnboundVariable]
    n_labels=0,  # the ticks are the annotations
    color="black",
    vertical=True,
    position_x=0.5,  # room for the "≤ 6" tick label on the left
    position_y=0.3,
    height=0.4,
    width=0.25,
    # Fixed sizes: VTK would otherwise shrink the text to fit the bar.
    title_font_size=36,
    label_font_size=32,
    unconstrained_font_size=True,
)
for text_prop in (
    scalar_bar.GetTitleTextProperty(),
    scalar_bar.GetLabelTextProperty(),
    scalar_bar.GetAnnotationTextProperty(),  # the tick labels
):
    text_prop.SetFontFamily(VTK_FONT_FILE)
    text_prop.SetFontFile(font_file)

# Posterior view (from -y with z up, as in cmb.visualization.plot_normal). Both meshes
# are centered at the origin in the folded frame, so the camera is set on the first
# panel only and link_views gives it to all four mesh panels.
plotter.subplot(0, mesh_cols["dipole"])
plotter.camera.focal_point = (0, 0, 0)
plotter.camera.position = (0, -1, 0)
plotter.camera.up = (0, 0, 1)
plotter.reset_camera()  # pyright: ignore[reportCallIssue]
plotter.camera.zoom(1.6)  # fill the panel width
plotter.link_views(
    [
        plotter.renderers.loc_to_index((row, col))
        for row in range(len(surfaces))
        for col in mesh_cols.values()
    ]
)

# %%
