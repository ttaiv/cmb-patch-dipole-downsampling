# %% Imports
import json
import pickle

import joblib
import mne
import numpy as np

import helpers
from config import (
    cerebellum_subsampling,
    cleaned_rank_file,
    cmb_dir,
    depth,
    dipole_fit_results_file,
    forward_1_layer_file,
    forward_dipole_file,
    inverse_dense_cerebellum_file,
    inverse_dipole_file,
    loose,
    noise_cov_file,
    overwrite,
    raw_rest_cleaned_for_cov_file,
    reject,
)

# %% Check outputs before any computation.
helpers.check_outputs_do_not_exist(
    [noise_cov_file, inverse_dense_cerebellum_file, inverse_dipole_file], overwrite
)

# %% Load raw data for info and noise covariance calculation.
raw_rest = mne.io.read_raw(raw_rest_cleaned_for_cov_file, preload=True)

# %% Get rank from file.
with open(cleaned_rank_file, "r") as f:
    rank = json.load(f)["rank"]
print(f"Using rank: {rank}")

# %% Compute noise covariance matrix.
noise_cov = mne.compute_raw_covariance(
    raw=raw_rest,
    reject=reject,
    method="auto",
    rank=rank,
)
assert isinstance(noise_cov, mne.Covariance)
_ = noise_cov.plot(info=raw_rest.info)

noise_cov.save(noise_cov_file, overwrite=overwrite)

# %% Set common parameters for inverses.
inverse_params = {
    "info": raw_rest.info,
    "noise_cov": noise_cov,
    "loose": loose,
    "depth": depth,
    "rank": rank,
}

# %% Make inverse operator for the full source space (dense cerebellum).
forward_full_src = mne.read_forward_solution(forward_1_layer_file)

areas_cortex = helpers.calculate_source_areas(forward_full_src["src"][0])
areas_cerebellum = helpers.calculate_source_areas(forward_full_src["src"][1])
areas_full = np.concatenate([areas_cortex, areas_cerebellum])

inv_op_full = mne.minimum_norm.make_inverse_operator(
    forward=forward_full_src, **inverse_params, source_cov=areas_full
)

mne.minimum_norm.write_inverse_operator(
    inverse_dense_cerebellum_file, inv_op_full, overwrite=overwrite
)

# %% Make inverse operator for the dipole cerebellum source space.
with open(cmb_dir / "data" / "cerebellum_geo", "rb") as f:
    cerebellum_geo = pickle.load(f)

forward_dipole_src = mne.read_forward_solution(forward_dipole_file)

areas_cortex_2 = helpers.calculate_source_areas(forward_dipole_src["src"][0])
assert np.allclose(areas_cortex, areas_cortex_2), "Cortex areas do not match!"

areas_dipole_cerebellum = helpers.calculate_cerebellum_patch_areas(
    cerebellum_src=forward_dipole_src["src"][1],
    cb_data=cerebellum_geo,
    cerebellum_subsampling=cerebellum_subsampling,
)
# Fix the order of the cerebellum_areas.
# Areas are in patch order, but the forward's sources are sorted by vertex index.
dipole_fit_results = joblib.load(dipole_fit_results_file)
dipole_cerebellum_indices = np.array(
    [result.dipole_cerebellum_idx for result in dipole_fit_results]
)
dipole_forward_order = np.argsort(dipole_cerebellum_indices)
assert np.array_equal(
    forward_dipole_src["src"][1]["vertno"],
    dipole_cerebellum_indices[dipole_forward_order],
), "Dipole source space does not match the dipole fit results!"
# Apply fix.
areas_dipole_cerebellum = areas_dipole_cerebellum[dipole_forward_order]

areas_dipole = np.concatenate([areas_cortex, areas_dipole_cerebellum])
inv_op_dipole = mne.minimum_norm.make_inverse_operator(
    forward=forward_dipole_src, **inverse_params, source_cov=areas_dipole
)
mne.minimum_norm.write_inverse_operator(
    inverse_dipole_file, inv_op_dipole, overwrite=overwrite
)
