# %% Imports
import os
import pickle

import mne
import pandas as pd
from tqdm import tqdm

import dipole
import helpers
from config import (
    cmb_dir,
    forward_1_layer_file,
    forward_3_layer_file,
    forward_dipole_file,
    get_localization_results_file,
    get_source_estimate_file,
    methods,
    overwrite,
    simulation_cerebellum_subsampling,
)

os.environ["QT_QPA_PLATFORM"] = "xcb"


# %% Helper functions
def get_peak_vertex_and_amplitude(estimate: mne.SourceEstimate):
    assert estimate.data is not None
    assert estimate.data.shape[1] == 1, "Expected single time point in source estimate."

    peak_row_idx, peak_time = estimate.get_peak(
        mode="abs",
        vert_as_index=True,
    )
    n_cortex_vertices = len(estimate.vertices[0])
    if peak_row_idx < n_cortex_vertices:
        peak_vertex = estimate.vertices[0][peak_row_idx]
        source_space = "cortex"
    else:
        peak_vertex = estimate.vertices[1][peak_row_idx - n_cortex_vertices]
        source_space = "cerebellum"

    # Sanity check
    peak_vertex_2 = estimate.get_peak(mode="abs", vert_as_index=False)[0]
    assert peak_vertex == peak_vertex_2, "Inconsistency in peak vertex calculation."

    return peak_vertex, source_space, peak_time, estimate.data[peak_row_idx, 0]


def evaluate_source_estimate(
    estimate: mne.SourceEstimate, label: mne.Label, fwd_src: dict, src_patch_dense: dict
) -> dict:
    peak_vertex, source_space, _, peak_amplitude = get_peak_vertex_and_amplitude(
        estimate
    )
    space_idx = 0 if source_space == "cortex" else 1
    peak_pos = fwd_src[space_idx]["rr"][peak_vertex, :]

    dist_from_center, dist_from_surf, label_center = dipole.evaluate_dipole_position(
        dipole_pos=peak_pos,
        label=label,
        fwd_src=src_patch_dense,
    )
    return {
        "label_name": label.name,
        "patch_vertices": label.vertices,
        "peak_vertex": peak_vertex,
        "source_space": source_space,
        "peak_amplitude": peak_amplitude,
        "peak_pos": peak_pos,
        "dist_from_center": dist_from_center,
        "dist_from_surf": dist_from_surf,
        "label_center": label_center,
    }


# %% Check outputs before any computation.
helpers.check_outputs_do_not_exist(
    [
        get_localization_results_file(method, src_type)
        for method in methods
        for src_type in ("full", "dipole")
    ],
    overwrite,
)

# %% Load data.
with open(cmb_dir / "data" / "cerebellum_geo", "rb") as f:
    cerebellum_geo = pickle.load(f)

# Labels of the simulated patches, they index the simulation (dense) cerebellum.
cerebellum_labels = helpers.get_subsampled_cerebellum_labels(
    cerebellum_geo,
    simulation_cerebellum_subsampling,
    set_hemi_cerebellum=False,
    copy_labels=True,
)
del cerebellum_geo  # free memory

fwd_dipole = mne.read_forward_solution(forward_dipole_file)
fwd_full = mne.read_forward_solution(forward_1_layer_file)
# Source space of the ground truth simulation for patch centers and surfaces.
src_simulation_cerebellum = mne.read_forward_solution(forward_3_layer_file)["src"][1]

# %% Make result data frames for each method.
for method in methods:
    results_dipole = []
    results_full = []
    for patch_idx, label in enumerate(tqdm(cerebellum_labels, desc=method)):
        estimate_full = mne.read_source_estimate(
            get_source_estimate_file(method, "full", patch_idx)
        )
        assert isinstance(estimate_full, mne.SourceEstimate)
        estimate_dipole = mne.read_source_estimate(
            get_source_estimate_file(method, "dipole", patch_idx)
        )
        assert isinstance(estimate_dipole, mne.SourceEstimate)

        result_full = evaluate_source_estimate(
            estimate=estimate_full,
            label=label,
            fwd_src=fwd_full["src"],
            src_patch_dense=src_simulation_cerebellum,
        )
        result_dipole = evaluate_source_estimate(
            estimate=estimate_dipole,
            label=label,
            fwd_src=fwd_dipole["src"],
            src_patch_dense=src_simulation_cerebellum,
        )
        results_full.append(result_full)
        results_dipole.append(result_dipole)

    pd.DataFrame(results_full).to_parquet(
        get_localization_results_file(method, "full"), index=False
    )
    pd.DataFrame(results_dipole).to_parquet(
        get_localization_results_file(method, "dipole"), index=False
    )
