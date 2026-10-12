# %% Imports
import os

import mne

from config import (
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

# Fix plotting on Linux wayland
os.environ["QT_QPA_PLATFORM"] = "xcb"

# %% Inspect BEM surfaces.
_ = mne.viz.plot_bem(subject, subjects_dir, brain_surfaces="white")


# %% Define helper function to make BEM and forward solution.
def make_bem_forward(
    conductivity: tuple, info: mne.Info, src: mne.SourceSpaces
) -> mne.Forward:
    bem_surfs = mne.make_bem_model(
        subject,
        ico=ico,
        conductivity=conductivity,
        subjects_dir=subjects_dir,
    )
    bem = mne.make_bem_solution(bem_surfs)

    forward = mne.make_forward_solution(
        info,
        trans_file,
        src,
        bem,
        mindist=mindist,
        n_jobs=4,
    )
    assert isinstance(forward, mne.Forward)
    return forward


# %% Read info and source space from files.
info = mne.io.read_info(raw_rest_cleaned_for_cov_file)
src = mne.read_source_spaces(src_file)

# %% Make one layer forward.
forward_1_layer = make_bem_forward(conductivity_one_layer, info, src)
mne.write_forward_solution(forward_1_layer_file, forward_1_layer, overwrite=True)

# %% Make three layer forward.
forward_3_layer = make_bem_forward(conductivity_three_layer, info, src)
mne.write_forward_solution(forward_3_layer_file, forward_3_layer, overwrite=overwrite)
