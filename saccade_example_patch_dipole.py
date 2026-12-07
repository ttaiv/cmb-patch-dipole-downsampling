# %% Imports.
import logging
import pickle
from pathlib import Path

import cmb
import joblib
import mne
import numpy as np

from helpers import (
    calculate_cerebellum_patch_areas,
    calculate_source_areas,
    convert_to_dipole_source_space,
    get_plot_data_from_stc,
)

logging.basicConfig(level=logging.INFO)

cerebellum_subsampling = "dense"

# %% Set input data.
subject = "pilot01"
some_number = "240216"

base_dir = Path("/m/nbe/project/cerebmeg/data")
cmb_dir = Path("/u/69/taivait1/unix/cmb_data")

subjects_dir = base_dir / "mri"
processed_meg_dir = base_dir / "triux" / "processed" / subject / some_number

trans_fname = processed_meg_dir / "trans" / f"{subject}-trans.fif"
evoked_fname = (
    processed_meg_dir
    / "evoked"
    / f"{subject}_{some_number}_saccade_tsss_mc_ica-ave.fif"
)
# NOTE: Left and condition "saccadelight" (matches first element of evokeds list)
cov_fname_left = processed_meg_dir / "inverse" / f"{subject}_saccadelight-left-cov.fif"

# The forward and dipole fit results from saccade_example_fit_dipoles.py
fwd_fname = Path.cwd() / "data" / f"{subject}_fwd.fif"
dipole_fit_results_fname = Path.cwd() / "data" / f"fit_results_{subject}_mag.joblib"

# %% Create the patch-dipole source space.
src_template = mne.read_forward_solution(fwd_fname)["src"]

dipole_fit_results = joblib.load(dipole_fit_results_fname)
# shape (815,)
dipole_indices = np.array(
    [result.dipole_cerebellum_idx for result in dipole_fit_results], dtype=np.int32
)
# shape (815, 3)
dipole_moments = np.array([result.dipole_moment for result in dipole_fit_results])

# Convert template to dipole source space.
src = convert_to_dipole_source_space(
    src_template,
    src_index=1,
    dipole_vertex_indices=dipole_indices,
    dipole_orientations=dipole_moments,
    copy=False,
)

# %% Create the patch-dipole forward solution.
fwd_patch_dipole_fname = Path.cwd() / "data" / f"{subject}_patch_dipole_fwd.fif"

# Skip time-consuming calculation if forward has been created already.
if not fwd_patch_dipole_fname.exists():
    bem_surfaces = mne.make_bem_model(
        subject,
        ico=5,
        conductivity=(0.3,),
        subjects_dir=subjects_dir,
    )
    bem = mne.make_bem_solution(surfs=bem_surfaces)
    info = mne.io.read_info(evoked_fname)
    trans = mne.read_trans(trans_fname)
    fwd = mne.make_forward_solution(
        info,
        trans,
        src,
        bem,
        mindist=3.0,
        n_jobs=2,
    )
    mne.write_forward_solution(fwd_patch_dipole_fname, fwd)
else:
    fwd = mne.read_forward_solution(fwd_patch_dipole_fname)

assert isinstance(fwd, mne.Forward)

# %% Make inverse and source estimate.
evoked_list = mne.read_evokeds(evoked_fname)
assert isinstance(evoked_list, list)
assert len(evoked_list) == 2
evoked = evoked_list[0]

noise_cov = mne.read_cov(cov_fname_left)

# Set prior source variance based on source areas.
with open("/u/69/taivait1/unix/cmb_data/data/cerebellum_geo", "rb") as f:
    cb_data = pickle.load(f)

areas_cortex = calculate_source_areas(fwd["src"][0])
areas_cerebellum = calculate_cerebellum_patch_areas(
    cerebellum_src=fwd["src"][1],
    cb_data=cb_data,
    cerebellum_subsampling=cerebellum_subsampling,
)
# Fix the order of the cerebellum_areas.
# Areas are in patch order, but the forward's sources are sorted by vertex index.
dipole_cerebellum_indices = np.array(
    [result.dipole_cerebellum_idx for result in dipole_fit_results]
)
dipole_forward_order = np.argsort(dipole_cerebellum_indices)
assert np.array_equal(
    fwd["src"][1]["vertno"],
    dipole_cerebellum_indices[dipole_forward_order],
), "Dipole source space does not match the dipole fit results!"
areas_cerebellum = areas_cerebellum[dipole_forward_order]

all_areas = np.concatenate([areas_cortex, areas_cerebellum])

inverse_operator = mne.minimum_norm.make_inverse_operator(
    info=evoked.info,
    forward=fwd,
    noise_cov=noise_cov,
    depth=None,  # pyright: ignore[reportArgumentType]
    fixed=True,  # pyright: ignore[reportArgumentType]
    rank=None,
    source_cov=all_areas,
)
stc = mne.minimum_norm.apply_inverse(
    evoked,
    inverse_operator,
    lambda2=1 / 9,
    method="dSPM",
)
assert isinstance(stc, mne.SourceEstimate)
stc.save(Path.cwd() / "data" / f"{subject}_patch_dipole_stc.h5", ftype="h5")

# %% Plot estimated activation at 130 ms.
# Take absolute value of activation before interpolating it onto the meshes, so that
# opposite-signed neighbouring sources don't cancel out in the interpolation.
cortex_data, cerebellum_data = get_plot_data_from_stc(
    stc=abs(stc),
    fwd_src=fwd["src"],
    time=0.13,
    cerebellum_geo=cb_data,
    cerebellum_subsampling=cerebellum_subsampling,
    cerebellum_idx=1,
)

plotter = cmb.visualization.plot_normal(
    src_cerebellum=fwd["src"][1],  # pyright: ignore[reportArgumentType]
    cerebellum_data=cerebellum_data,
    src_cortex=fwd["src"][0],
    cortex_data=cortex_data,
    cmap="Reds",
    clim=(6, 20),
    show=False,
)
plotter.add_title("dSPM")
plotter.show()
