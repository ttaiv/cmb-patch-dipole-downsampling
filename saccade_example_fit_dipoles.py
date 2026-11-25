# %% Imports.
import logging
import pickle
from pathlib import Path

import joblib
import mne
import numpy as np
import pandas as pd

from dipole import (
    PosRestrictedDipoleFitResult,
    activate_patch_and_fit_dipole_with_pos_restriction,
    evaluate_dipoles_positions,
)
from helpers import (
    get_subsampled_cerebellum_labels,
)

logging.basicConfig(level=logging.INFO)

# %% Set input data.
subject = "pilot01"
some_number = "240216"

base_dir = Path("/m/nbe/project/cerebmeg/data")
cmb_dir = Path("/u/69/taivait1/unix/cmb_data")

processed_meg_dir = base_dir / "triux" / "processed" / subject / some_number
evoked_fname = (
    processed_meg_dir
    / "evoked"
    / f"{subject}_{some_number}_saccade_tsss_mc_ica-ave.fif"
)

# The forward solution from saccade_example.py
fwd_fname = Path.cwd() / "data" / f"{subject}_fwd.fif"

# %% Get labels for cerebellum patches.
cerebellum_subsampling = "dense"

with open(cmb_dir / "data" / "cerebellum_geo", "rb") as f:
    cb_data = pickle.load(f)

# list of mne.label.Label
cerebellum_labels = get_subsampled_cerebellum_labels(
    cb_data,
    subsampling=cerebellum_subsampling,
    set_hemi_cerebellum=False,
    copy_labels=True,
)
del cb_data  # free memory

# %% Load forward solution and info.
fwd = mne.read_forward_solution(fwd_fname)
info = mne.io.read_info(evoked_fname)

# %% Restrict forward and info to magnetometers only.
mag_channels = mne.pick_types(info, meg="mag", eeg=False)  # pyright: ignore[reportArgumentType]
info_mag = mne.pick_info(info, mag_channels)
fwd = mne.pick_channels_forward(fwd, include=info_mag["ch_names"], copy=False)

# %% Prepare fixed orientation forward solution for dipole fitting.
fwd_fixed = mne.convert_forward_solution(
    fwd, force_fixed=True, use_cps=False, copy=True
)

# %% Fit dipoles.
fit_results: list[PosRestrictedDipoleFitResult] = []
for label in cerebellum_labels:
    result = activate_patch_and_fit_dipole_with_pos_restriction(
        fwd_free_ori=fwd,
        fwd_fixed_ori=fwd_fixed,
        cerebellum_label=label,
        dipole_pos_restriction="patch",
        source_amplitude=100e-9,
    )
    fit_results.append(result)

dipole_fit_results_fname = Path.cwd() / "data" / f"fit_results_{subject}_mag.joblib"
joblib.dump(fit_results, dipole_fit_results_fname)

# %% Print stats about dipole fit.
dipole_positions = [result.dipole_pos for result in fit_results]
distances_from_center, distances_from_surf = evaluate_dipoles_positions(
    dipole_positions=dipole_positions,
    cerebellum_labels=cerebellum_labels,
    cerebellum_fwd_src=fwd["src"][1],
)
print(f"Mean distance from patch center: {distances_from_center.mean() * 1000:.2f} mm")
print(
    f"Mean distance from closest patch vertex: {distances_from_surf.mean() * 1000:.2f} mm"
)
print(pd.Series(distances_from_center * 1000).describe())

fit_scores = np.array([result.dipole_gof for result in fit_results])
print(pd.Series(fit_scores).describe())

# %%
