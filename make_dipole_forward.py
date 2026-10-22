# %% Import
import joblib
import mne
import numpy as np

import helpers
from config import (
    bem_1_layer_file,
    dipole_fit_results_file,
    forward_1_layer_file,
    forward_dipole_file,
    mindist,
    overwrite,
    raw_rest_cleaned_for_cov_file,  # could also be the for noise file, just need info
    trans_file,
)

# %% Check outputs before any computation.
helpers.check_outputs_do_not_exist([forward_dipole_file], overwrite)

# %% Load the source space to use as a template.
# Take it from the forward used in the dipole fit: its source space is in head
# coordinates like the fitted dipole moments
src_template = mne.read_forward_solution(forward_1_layer_file)["src"]

# %% Load dipole fit results.
dipole_fit_results = joblib.load(dipole_fit_results_file)
# shape (815,)
dipole_indices = np.array(
    [result.dipole_cerebellum_idx for result in dipole_fit_results], dtype=np.int32
)
# shape (815, 3)
dipole_moments = np.array([result.dipole_moment for result in dipole_fit_results])

# %% Convert template to dipole source space.
src_dipole = helpers.convert_to_dipole_source_space(
    src_template,
    src_index=1,
    dipole_vertex_indices=dipole_indices,
    dipole_orientations=dipole_moments,
    copy=False,
)

# %% Prints stats for the dipole source space.
print("-------Cortex stats-------")
helpers.print_stats_for_source_space(src_dipole[0])  # pyright: ignore[reportArgumentType]

print("-------Cerebellum stats-------")
helpers.print_stats_for_source_space(src_dipole[1])  # pyright: ignore[reportArgumentType]


# %% Make a forward solution for the dipole source space.
info = mne.io.read_info(raw_rest_cleaned_for_cov_file)

bem = mne.read_bem_solution(bem_1_layer_file)
fwd = mne.make_forward_solution(
    info,
    trans_file,
    src_dipole,
    bem,
    mindist=mindist,
    n_jobs=4,
)
mne.write_forward_solution(forward_dipole_file, fwd, overwrite=overwrite)

# %%
