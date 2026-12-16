# %% Imports.
import os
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

# Fix plotting on Linux wayland
os.environ["QT_QPA_PLATFORM"] = "xcb"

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
    "full": data_dir / f"{subject}_stc.h5",
    "dipole": data_dir / f"{subject}_patch_dipole_stc.h5",
}
fwd_fnames = {
    "full": data_dir / f"{subject}_fwd.fif",
    "dipole": data_dir / f"{subject}_patch_dipole_fwd.fif",
}
src_type_labels = {"full": "Full", "dipole": "Patch-dipole"}

with open(cmb_dir / "data" / "cerebellum_geo", "rb") as f:
    cb_data = pickle.load(f)

# %% Get the plotted values on the cortex and cerebellum meshes.
# Only the source spaces are needed, so don't read the (large) forward solutions.
srcs: dict[str, mne.SourceSpaces] = {}
plot_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
for src_type in src_type_labels:
    stc = mne.read_source_estimate(stc_fnames[src_type], subject=subject)
    assert isinstance(stc, mne.SourceEstimate)
    srcs[src_type] = mne.read_source_spaces(fwd_fnames[src_type])
    # Take absolute value of activation before interpolating it onto the meshes, so
    # that opposite-signed neighbouring sources don't cancel out in the interpolation.
    plot_data[src_type] = get_plot_data_from_stc(
        stc=abs(stc),
        fwd_src=srcs[src_type],
        time=time,
        cerebellum_geo=cb_data,
        cerebellum_subsampling=cerebellum_subsampling,
        cerebellum_idx=1,
    )


# %% Plot full and patch-dipole estimates side by side with linked views.
def make_mesh(src_space: dict, data: np.ndarray) -> pv.PolyData:
    """Mesh of all vertices of the source space with the data in each vertex."""
    mesh = pv.PolyData.from_regular_faces(src_space["rr"], src_space["tris"])
    mesh.point_data["value"] = data
    return mesh


# Color bar ticks as annotations, so that the clipped ends can be labeled "≤ 6" /
# "≥ 20" (VTK color bars have no extension arrows). An end is marked only if some
# plotted cortex or cerebellum value is beyond it.
all_values = np.concatenate([np.concatenate(data) for data in plot_data.values()])
ticks = np.linspace(*clim, 3)
tick_labels = [f"{tick:g}" for tick in ticks]
if all_values.min() < clim[0]:
    tick_labels[0] = f"\u2264 {tick_labels[0]}"
if all_values.max() > clim[1]:
    tick_labels[-1] = f"\u2265 {tick_labels[-1]}"
annotations = dict(zip(ticks.tolist(), tick_labels))

# Columns: full, patch-dipole, color bar.
plotter = pvqt.BackgroundPlotter(
    shape=(1, 3),
    col_weights=[1, 1, 0.3],
    window_size=(1700, 700),
    border=False,
    title=f"{method} at {time * 1000:.0f} ms",
)
plotter.set_background("white")
for col, (src_type, (cortex_data, cerebellum_data)) in enumerate(plot_data.items()):
    plotter.subplot(0, col)
    for src_space, data in zip(srcs[src_type], (cortex_data, cerebellum_data)):
        actor = plotter.add_mesh(
            make_mesh(src_space, data),
            scalars="value",
            cmap=cmap,
            clim=clim,
            show_scalar_bar=False,
            annotations=annotations,
        )
    title = plotter.add_text(
        src_type_labels[src_type],
        position=(0.5, 0.95),
        viewport=True,
        font_size=20,
        color="black",
        font_file=font_file,
    )
    title.prop.justification_horizontal = "center"
    title.prop.justification_vertical = "top"

# One color bar in its own column (all meshes have the same color map and limits).
plotter.subplot(0, 2)
scalar_bar = plotter.add_scalar_bar(
    title=method,
    mapper=actor.mapper,  # pyright: ignore[reportPossiblyUnboundVariable]
    n_labels=0,  # the ticks are the annotations
    color="black",
    vertical=True,
    position_x=0.45,  # room for the "≤ 6" tick label on the left
    position_y=0.2,
    height=0.6,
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

# Posterior view centered on the cerebellum, as in cmb.visualization.plot_normal. Set
# on the first view only: link_views gives both mesh views its camera.
plotter.subplot(0, 0)
plotter.camera.focal_point = make_mesh(
    srcs["full"][1],  # pyright: ignore[reportArgumentType]
    plot_data["full"][1],
).center
plotter.camera.position = np.array(plotter.camera.focal_point) + (0, -1, 0)
plotter.camera.up = (0, 0, 1)
plotter.reset_camera()  # pyright: ignore[reportCallIssue]
plotter.camera.zoom(1.4)  # fill the panels below the titles
plotter.link_views([0, 1])

# %%
