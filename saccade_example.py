# %% Imports.
import logging
import pickle
from pathlib import Path

import cmb
import mne
import numpy as np

from helpers import calculate_source_areas, get_plot_data_from_stc

logging.basicConfig(level=logging.INFO)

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

# %% Create the source space
segmentation = cmb.segment_cerebellum(
    subject,
    subjects_dir,
    cmb_dir,
)
cerebellum_subsampling = "dense"
cerebellum_surf_fname = (
    subjects_dir / subject / "surf" / f"cerebellum_{cerebellum_subsampling}.white"
)
if not cerebellum_surf_fname.exists():
    _, _ = cmb.create_cerebellar_surface(
        subject,
        segmentation,
        subjects_dir,
        cmb_dir,
        cerebellum_subsampling=cerebellum_subsampling,
        save_mesh=True,
        overwrite=False,
        registration_caching=False,
    )
else:
    print("Cerebellar surface already exists, skipping creation.")

src = cmb.setup_full_source_space(
    subject,
    cerebellum_subsampling=cerebellum_subsampling,
    subjects_dir=subjects_dir,
    cerebellum_surf_fname=cerebellum_surf_fname,
    spacing="oct6",
)

# %% Create the forward solution.
fwd_fname = Path.cwd() / "data" / f"{subject}_fwd.fif"

# Skip time-consuming calculation if forward has been created already.
if not fwd_fname.exists():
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
    mne.write_forward_solution(fwd_fname, fwd)
else:
    fwd = mne.read_forward_solution(fwd_fname)

assert isinstance(fwd, mne.Forward)

# %% Make inverse and source estimate.
evoked_list = mne.read_evokeds(evoked_fname)
assert isinstance(evoked_list, list)
assert len(evoked_list) == 2
evoked = evoked_list[0]

noise_cov = mne.read_cov(cov_fname_left)

# Set prior source variance based on source areas.
cortex_areas = calculate_source_areas(fwd["src"][0])
cerebellum_areas = calculate_source_areas(fwd["src"][1])
all_areas = np.concatenate([cortex_areas, cerebellum_areas])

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
stc.save(Path.cwd() / "data" / f"{subject}_stc.h5", ftype="h5")

# %% Load cerebellum geometry data.
with open("/u/69/taivait1/unix/cmb_data/data/cerebellum_geo", "rb") as f:
    cb_data = pickle.load(f)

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
