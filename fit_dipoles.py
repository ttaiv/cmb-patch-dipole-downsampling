# %% Imports
import os
import pickle

import joblib
import mne
import numpy as np
import pandas as pd

import dipole
import helpers
from config import (
    cmb_dir,
    dipole_fit_results_file,
    forward_1_layer_file,
    inverse_cerebellum_subsampling,
    overwrite,
    raw_rest_cleaned_for_cov_file,  # could also be the for noise file, just need info
)

# Fix plotting on Linux wayland
os.environ["QT_QPA_PLATFORM"] = "xcb"

# %% Check outputs before any computation.
helpers.check_outputs_do_not_exist([dipole_fit_results_file], overwrite)

# %% Get labels for cerebellum patches.
with open(cmb_dir / "data" / "cerebellum_geo", "rb") as f:
    cb_data = pickle.load(f)

# list of mne.label.Label
cerebellum_labels = helpers.get_subsampled_cerebellum_labels(
    cb_data, subsampling=inverse_cerebellum_subsampling, set_hemi_cerebellum=False
)

# %% Load forward solution and info.
fwd = mne.read_forward_solution(forward_1_layer_file)
info = mne.io.read_info(raw_rest_cleaned_for_cov_file)
# %% Restrict forward and info to magnetometers only.
mag_channels = mne.pick_types(info, meg="mag", eeg=False)  # pyright: ignore[reportArgumentType]
info_mag = mne.pick_info(info, mag_channels)
fwd = mne.pick_channels_forward(fwd, include=info_mag["ch_names"], copy=False)

# %% Prepare fixed orientation forward solution for dipole fitting.
fwd_fixed = mne.convert_forward_solution(
    fwd, force_fixed=True, use_cps=False, copy=True
)

# %% Fit dipoles.
fit_results: list[dipole.PosRestrictedDipoleFitResult] = []
for label in cerebellum_labels:
    result = dipole.activate_patch_and_fit_dipole_with_pos_restriction(
        fwd_free_ori=fwd,
        fwd_fixed_ori=fwd_fixed,
        cerebellum_label=label,
        dipole_pos_restriction="patch",
        source_amplitude=100e-9,
    )
    fit_results.append(result)

joblib.dump(fit_results, dipole_fit_results_file)

# Code below is for evaluating the dipole fitting results.

# %% Evaluate dipole positions.
n_cortex_verts = fwd["src"][0]["nuse"]

dipole_positions = [result.dipole_pos for result in fit_results]
distances_from_center, distances_from_surf = dipole.evaluate_dipoles_positions(
    dipole_positions=dipole_positions,
    cerebellum_labels=cerebellum_labels,
    cerebellum_fwd_src=fwd["src"][1],
)
print(f"Mean distance from patch center: {distances_from_center.mean() * 1000:.2f} mm")
print(
    f"Mean distance from closest patch vertex: {distances_from_surf.mean() * 1000:.2f} mm"
)
print(pd.Series(distances_from_center * 1000).describe())

# %% Plot distributions
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 2, figsize=(12, 5), squeeze=True)
ax[0].hist(distances_from_center * 1000)
ax[0].set_title("Distance from Patch Center (mm)")

ax[1].violinplot(distances_from_center * 1000, showmedians=True)
ax[1].set_title("Distance from Patch Center (mm)")

plt.show()

# %% See how well the dipoles fit the data.
fit_scores = np.array([result.dipole_gof for result in fit_results])
print(pd.Series(fit_scores).describe())

# %%
# Commented out code below is for investigating dipole fits with plots.
"""
# %% Plot worst dipoles based on goodness of fit.
ascending_indices = np.argsort(fit_scores)

for idx in ascending_indices[:5]:
    label = cerebellum_labels[idx]
    result = fit_results[idx]

    dipole_pos = result.dipole_pos
    dipole_moment = result.dipole_moment
    sources = result.sources

    cerebellum_activation = sources[n_cortex_verts:]
    activation_to_plot = cmb.visualization.morph_cerebellum_data(
        cerebellum_activation,
        fwd_cerebellum_src=fwd["src"][1],
        cerebellum_geo=cb_data,
        subsampling=inverse_cerebellum_subsampling,
        smoothing_steps=0,
    )
    plotter = cmb.visualization.plot_normal(
        src_cerebellum=fwd["src"][1],
        cerebellum_data=activation_to_plot,
        src_cortex=fwd["src"][0],
        cortex_data=None,
        cmap="Blues",
        clim=None,
        show=False,
    )
    dipole.add_dipole_to_plot(
        plotter=plotter,
        dipole=(dipole_pos, dipole_moment),
        scale=0.01,
        color="red",
        label="Dipole",
    )
    plotter.actors["cerebellum_mesh"].prop.opacity = 0.9  # pyright: ignore[reportAttributeAccessIssue]
    plotter.show()


# %% Plot dipoles that are farthest from the patch surface.
n_cortex_verts = fwd["src"][0]["nuse"]

descending_indices = np.argsort(distances_from_surf)[::-1]

for idx in descending_indices[:5]:
    label = cerebellum_labels[idx]
    result = fit_results[idx]

    dipole_pos = result.dipole_pos
    dipole_moment = result.dipole_moment
    sources = result.sources

    dist_from_center = distances_from_center[idx]
    dist_from_surf = distances_from_surf[idx]

    print(f"Dipole distance from patch center: {dist_from_center * 1000:.2f} mm")
    print(f"Dipole distance to closest patch vertex: {dist_from_surf * 1000:.2f} mm")

    cerebellum_activation = sources[n_cortex_verts:]
    activation_to_plot = cmb.visualization.morph_cerebellum_data(
        cerebellum_activation,
        fwd_cerebellum_src=fwd["src"][1],
        cerebellum_geo=cb_data,
        subsampling=inverse_cerebellum_subsampling,
        smoothing_steps=0,
    )
    plotter = cmb.visualization.plot_normal(
        src_cerebellum=fwd["src"][1],
        cerebellum_data=activation_to_plot,
        src_cortex=fwd["src"][0],
        cortex_data=None,
        cmap="Blues",
        clim=None,
        show=False,
    )
    dipole.add_dipole_to_plot(
        plotter=plotter,
        dipole=(dipole_pos, dipole_moment),
        scale=0.01,
        color="red",
        label="Dipole",
    )
    plotter.actors["cerebellum_mesh"].prop.opacity = 0.9  # pyright: ignore[reportAttributeAccessIssue]
    plotter.show()
"""
