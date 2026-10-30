# %% Imports.
import json
import logging
import os
import pickle

import cmb
import mne
import numpy as np
from scipy.spatial import KDTree

import helpers
from config import (
    cerebellum_mesh_mismatch_file,
    cmb_dir,
    cortex_spacing,
    inverse_cerebellum_subsampling,
    inverse_src_file,
    overwrite,
    simulation_cerebellum_subsampling,
    simulation_src_file,
    subject,
    subjects_dir,
)

os.environ["QT_QPA_PLATFORM"] = "xcb"  # compatibility with Linux wayland
logging.basicConfig(level=logging.DEBUG)

# Sanity limit for the mesh mismatch, a larger one means a failed atlas fit.
max_allowed_mismatch = 10e-3  # m

# %% Check outputs before any computation.
# Existing source spaces are skipped below, the mismatch is measured on every run.
helpers.check_outputs_do_not_exist([cerebellum_mesh_mismatch_file], overwrite)

# %% Make sure CMB data is available
cmb.get_cerebellum_data(cmb_dir)

# %% Segmentation and atlas fitting.
segmentation = cmb.segment_cerebellum(
    subject, subjects_dir, cmb_dir, intermediate_caching=True
)

# %% Source space creation for simulation and inverse subsamplings.
# The cerebellar surfaces are fitted separately for each subsampling. The atlas
# registration differs between runs, so the inverse mesh has a small geometry error
# compared to the simulation (ground truth) mesh, like a real head model would.
# The saved surfaces are the fixed inputs from here on, refitting gives other meshes.
src_files = {
    simulation_cerebellum_subsampling: simulation_src_file,
    inverse_cerebellum_subsampling: inverse_src_file,
}
for cerebellum_subsampling, src_file in src_files.items():
    if src_file.exists() and not overwrite:
        print(f"Skipping existing {cerebellum_subsampling} source space: {src_file}")
        continue

    _, _ = cmb.create_cerebellar_surface(
        subject,
        segmentation,
        subjects_dir,
        cmb_dir,
        cerebellum_subsampling,
        overwrite=overwrite,
    )
    src = cmb.setup_full_source_space(
        subject, cerebellum_subsampling, subjects_dir, spacing=cortex_spacing
    )
    print(f"Cortex stats ({cerebellum_subsampling})")
    print("------------")
    helpers.print_stats_for_source_space(src[0])  # pyright: ignore[reportArgumentType]
    print()

    print(f"Cerebellum stats ({cerebellum_subsampling})")
    print("----------------")
    helpers.print_stats_for_source_space(src[1])  # pyright: ignore[reportArgumentType]

    mne.write_source_spaces(src_file, src, overwrite=overwrite)

# %% Measure the mismatch between the simulation and inverse cerebellum meshes.
# In the atlas, the inverse (sparse) vertices are a subset of the simulation (dense)
# ones, so each inverse vertex has a corresponding simulation vertex.
with open(cmb_dir / "data" / "cerebellum_geo", "rb") as f:
    dw_data = pickle.load(f)["dw_data"]
simulation_global = dw_data[simulation_cerebellum_subsampling]
inverse_global = dw_data[inverse_cerebellum_subsampling]
del dw_data  # free memory
inverse_in_simulation = np.searchsorted(simulation_global, inverse_global)
assert np.array_equal(simulation_global[inverse_in_simulation], inverse_global), (
    "The inverse subsampling is not a subset of the simulation subsampling!"
)

simulation_rr = mne.read_source_spaces(simulation_src_file)[1]["rr"]
inverse_rr = mne.read_source_spaces(inverse_src_file)[1]["rr"]
# Distance to the corresponding vertex and to the closest vertex of the simulation mesh.
corresponding_dist = np.linalg.norm(
    simulation_rr[inverse_in_simulation] - inverse_rr, axis=1
)
closest_dist, _ = KDTree(simulation_rr).query(inverse_rr)


def describe_mm(distances: np.ndarray) -> dict[str, float]:
    """Summary statistics of distances in mm."""
    distances_mm = distances * 1e3
    return {
        "mean": float(np.mean(distances_mm)),
        "median": float(np.median(distances_mm)),
        "p95": float(np.percentile(distances_mm, 95)),
        "max": float(np.max(distances_mm)),
    }


mismatch = {
    "subject": subject,
    "simulation_subsampling": simulation_cerebellum_subsampling,
    "inverse_subsampling": inverse_cerebellum_subsampling,
    "n_inverse_vertices": len(inverse_rr),
    "corresponding_vertex_distance_mm": describe_mm(corresponding_dist),
    "closest_vertex_distance_mm": describe_mm(closest_dist),
}
print(json.dumps(mismatch, indent=2))
with open(cerebellum_mesh_mismatch_file, "w") as f:
    json.dump(mismatch, f, indent=2)

assert corresponding_dist.max() < max_allowed_mismatch, (
    f"Inverse and simulation cerebellum meshes differ by up to "
    f"{corresponding_dist.max() * 1e3:.1f} mm. Is one of the atlas fits broken?"
)
