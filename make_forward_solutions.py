# %% Imports
import mne

from config import (
    bem_1_layer_file,
    bem_3_layer_file,
    conductivity_one_layer,
    conductivity_three_layer,
    forward_1_layer_file,
    forward_3_layer_file,
    ico,
    mindist,
    overwrite,
    raw_rest_cleaned_for_cov_file,  # could also be the for noise file, just need info
    src_file,
    subject,
    subjects_dir,
    trans_file,
)

# %% Inspect BEM surfaces.
# _ = mne.viz.plot_bem(subject, subjects_dir, brain_surfaces="white")

# %% Define common parameters for BEM and forward solutions.
bem_model_params = {
    "subject": subject,
    "ico": ico,
    "subjects_dir": subjects_dir,
}
forward_params = {
    "info": mne.io.read_info(raw_rest_cleaned_for_cov_file),
    "trans": trans_file,
    "src": mne.read_source_spaces(src_file),
    "mindist": mindist,
    "n_jobs": 4,
}

# %% Make one layer forward.
bem_1_layer = mne.make_bem_solution(
    surfs=mne.make_bem_model(conductivity=conductivity_one_layer, **bem_model_params)
)
mne.write_bem_solution(bem_1_layer_file, bem_1_layer, overwrite=overwrite)

forward_1_layer = mne.make_forward_solution(bem=bem_1_layer, **forward_params)
mne.write_forward_solution(forward_1_layer_file, forward_1_layer, overwrite=overwrite)

# %% Make three layer forward.
bem_3_layer = mne.make_bem_solution(
    surfs=mne.make_bem_model(conductivity=conductivity_three_layer, **bem_model_params)
)
mne.write_bem_solution(bem_3_layer_file, bem_3_layer, overwrite=overwrite)

forward_3_layer = mne.make_forward_solution(bem=bem_3_layer, **forward_params)
mne.write_forward_solution(forward_3_layer_file, forward_3_layer, overwrite=overwrite)
