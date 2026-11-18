# %% Imports
import os
import pickle

import numpy as np
import pyvista as pv
import pyvistaqt as pvqt

from config import cmb_dir

# VTK renders through X11, so Qt must use xcb on Wayland too.
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

# %% Settings
subsampling = "dense"  # "dense" or "sparse" atlas mesh
# Colors (RGB, 0-255) of the lobules shown in the reference lobule figure, sampled
# from it. Both hemispheres of a lobule get the same color.
figure_colors = {
    "IV": (252, 140, 20),
    "V": (52, 180, 52),
    "VI": (236, 44, 44),
    "crus I": (164, 116, 212),
    "crus II": (156, 100, 84),
    "VIIb": (252, 132, 220),
    "VIIIa": (140, 140, 140),
    "VIIIb": (212, 212, 36),
    "IX": (28, 212, 236),
    "white matter": (228, 252, 220),
}
# Labels that are not in the figure, in colors not used there (the figure's vermis
# IV lavender (212, 212, 244) included).
other_colors = {
    "I-III": (25, 40, 140),  # navy
    "X": (130, 0, 40),  # maroon
    "vermis VI": (60, 115, 255),  # royal blue
    "vermis VII": (180, 255, 0),  # chartreuse
    "vermis VIII": (0, 128, 128),  # teal
    "vermis IX": (255, 205, 0),  # gold
    "vermis X": (0, 80, 30),  # dark green
}
unassigned_color = (0, 0, 0)  # vertices without a lobule (code 0)

# %% Load the atlas
with open(cmb_dir / "data" / "cerebellum_geo", "rb") as f:
    cerebellum_geo = pickle.load(f)

vertex_indices = cerebellum_geo["dw_data"][subsampling]
verts = cerebellum_geo["verts_inflated_fs"][vertex_indices]
tris = cerebellum_geo["dw_data"][f"{subsampling}_tris"]
# Lobule code of every vertex of the full-resolution atlas mesh (0 = unassigned).
surface_codes = cerebellum_geo["parcellation"]["surface"]
codes = surface_codes[vertex_indices]

# %% Lobule names and colors
# Each major label covers the vertices of one lobule code (plus some unassigned
# ones), so its code is the most common nonzero code among its vertices.
lobules = []
for label in cerebellum_geo["parcellation"]["major labels"]:
    label_codes = surface_codes[label.vertices]
    label_codes = label_codes[label_codes != 0]
    lobules.append((int(np.bincount(label_codes).argmax()), label.name))

# Color by lobule name without the hemisphere prefix ("lh IV" -> "IV").
lobule_colors = {}
for code, name in lobules:
    lobule = name.removeprefix("lh ").removeprefix("rh ")
    rgb = figure_colors.get(lobule, other_colors.get(lobule))
    if rgb is None:
        raise ValueError(f"No color for label {name!r}")
    lobule_colors[code] = tuple(c / 255 for c in rgb)

unassigned_rgb = tuple(c / 255 for c in unassigned_color)
vertex_colors = np.array([lobule_colors.get(code, unassigned_rgb) for code in codes])
present_codes = set(np.unique(codes))
legend_entries = [
    [name, lobule_colors[code]] for code, name in lobules if code in present_codes
]
if 0 in present_codes:
    legend_entries.append(["unassigned", unassigned_rgb])

# %% Interactive plot
mesh = pv.PolyData(verts, np.column_stack([np.full(len(tris), 3), tris]))
mesh.point_data["colors"] = vertex_colors

plotter = pvqt.BackgroundPlotter(title="Cerebellar lobules (inflated atlas)")
plotter.background_color = "white"  # pyright: ignore[reportAttributeAccessIssue]
plotter.add_mesh(mesh, scalars="colors", rgb=True, smooth_shading=True)
legend = plotter.add_legend(
    legend_entries,  # pyright: ignore[reportArgumentType]
    bcolor="white",
    face="rectangle",
    size=(0.2, 0.9),
)
# Right edge, full height (pyvista's loc misplaces such a tall legend).
legend.SetPosition(0.78, 0.05)
legend.SetPosition2(0.2, 0.9)
# VTK draws an entry's text in the entry color, which makes the light colors
# unreadable. Entries without a color use the (black) text property instead, so give
# each entry a square colored by its own RGB scalars.
legend.GetEntryTextProperty().SetColor(0, 0, 0)
for i, (name, color) in enumerate(legend_entries):
    square = pv.Rectangle(np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0]])).triangulate()
    square.cell_data["rgb"] = np.tile(
        (np.array(color) * 255).astype(np.uint8), (square.n_cells, 1)
    )
    square.cell_data.active_scalars_name = "rgb"
    legend.SetEntry(i, square, name, [-1.0, -1.0, -1.0])
# Posterior view: the inflated atlas mesh has y and z swapped relative to the MRI
# frame (see plot_dipole_fit_results.py), so look from -z with y up.
center = np.array(mesh.center)
plotter.camera.focal_point = center
plotter.camera.position = center + (0, 0, -1)
plotter.camera.up = (0, 1, 0)
plotter.reset_camera()  # pyright: ignore[reportCallIssue]

# %%
