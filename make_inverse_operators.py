# %% Imports
import json
import os
import pickle

import mne
import numpy as np
from config import (
    cerebellum_subsampling,
    cleaned_rank_file,
    cmb_dir,
    depth,
    forward_1_layer_file,
    forward_dipole_file,
    inverse_dense_cerebellum_file,
    inverse_dipole_file,
    loose,
    noise_cov_file,
    raw_rest_cleaned_for_cov_file,
    reject,
)

import helpers

# Fix plotting on Linux wayland
os.environ["QT_QPA_PLATFORM"] = "xcb"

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

noise_cov.save(noise_cov_file)

# %%
# %% Load data and set common parameters.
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

mne.minimum_norm.write_inverse_operator(inverse_dense_cerebellum_file, inv_op_full)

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
areas_dipole = np.concatenate([areas_cortex, areas_dipole_cerebellum])

inv_op_dipole = mne.minimum_norm.make_inverse_operator(
    forward=forward_dipole_src, **inverse_params, source_cov=areas_dipole
)
mne.minimum_norm.write_inverse_operator(inverse_dipole_file, inv_op_dipole)
