import os
from pathlib import Path
from typing import Literal

import numpy as np

# Input data
_base_dir = Path("/m/nbe/project/cerebmeg/data/dipole_validation")
subjects_dir = _base_dir / "freesurfer"
cmb_dir = Path("/u/69/taivait1/unix/cmb_data")
# SUBJECT environment variable overrides the default
subject = os.environ.get("SUBJECT", "sub-s02y2")

_meg_dir = _base_dir / "megdata" / subject
raw_rest_file = (
    _meg_dir / f"{subject}_ses-01_task-restEO_run-01_proc-tsssmctrans_meg.fif"
)
trans_file = _meg_dir / f"{subject}_ses-01_coreg-transfile.fif"

# Preprocessing
notch_freqs = np.array([50.0, 100])
l_freq = 0.3
h_freq = 100.0

# Source space parameters
# Ground truth is simulated on the dense cerebellum, estimation uses the sparse one.
simulation_cerebellum_subsampling = "dense"
inverse_cerebellum_subsampling = "sparse"
cortex_spacing = "oct6"

# Forward solution parameters
mindist = 3.0  # mm
ico = 5  # raise to 5 because smaller mindist
# Outer skull and scalp of the three layer BEM, coarser to fit the solution in memory.
ico_outer = 4
conductivity_one_layer = (0.3,)
conductivity_three_layer = (0.3, 0.006, 0.3)

# Inverse solution parameters
loose = 0.2
depth = 0.8
lambda2 = 1.0 / 9.0
methods = ["dSPM", "sLORETA"]

# Epoching
reject = {
    "grad": 4000e-13,  # T / m (gradiometers)
    "mag": 4e-12,  # T (magnetometers)
}

# Simulation parameters
nave = 200
source_current_density = 1e-3  # Am/m^2
# Peak of the simulated waveform (s), the source estimates are cropped to it.
peak_time = 0.25
# Poisson disc simulation patches, sampled separately for each subject.
# Radius 7.5 mm gives about the area of a CMB patch (~150 mm^2).
n_poisson_patches = 1000
poisson_patch_radius = 7.5  # mm
poisson_patch_spacing = 7.5  # mm, minimum geodesic distance between patch centers
poisson_patch_seed = int(subject[5:7])  # from the subject number, e.g. 2 for sub-s02y2

# Output files
_src_dir = _base_dir / "src" / subject
simulation_src_file = (
    _src_dir / f"{subject}_{cortex_spacing}_{simulation_cerebellum_subsampling}_src.fif"
)
inverse_src_file = (
    _src_dir / f"{subject}_{cortex_spacing}_{inverse_cerebellum_subsampling}_src.fif"
)
# Distances between the separately fitted simulation and inverse cerebellum meshes.
cerebellum_mesh_mismatch_file = _src_dir / f"{subject}_cerebellum_mesh_mismatch.json"
_meg_processed_dir = _base_dir / "meg_processed" / subject
ica_file = _meg_processed_dir / f"{subject}_ica.fif"
ica_report_file = _meg_processed_dir / f"{subject}_ica_report.html"
ica_with_exclude_file = _meg_processed_dir / f"{subject}_excluded_ica.fif"
# Used for adding resting state noise.
raw_rest_cleaned_for_noise_file = _meg_processed_dir / f"{subject}_rest_noise_raw.fif"
# Used for estimating noise covariance matrix for inverse model.
raw_rest_cleaned_for_cov_file = _meg_processed_dir / f"{subject}_rest_cov_raw.fif"
cleaned_rank_file = _meg_processed_dir / f"{subject}_cleaned_rank.json"

_forward_dir = _base_dir / "forward" / subject
bem_1_layer_file = _forward_dir / f"{subject}_ico{ico}_1_layer_bem-sol.fif"
forward_1_layer_file = (
    _forward_dir
    / f"{subject}_{cortex_spacing}_{inverse_cerebellum_subsampling}_1_layer_fwd.fif"
)
bem_3_layer_file = _forward_dir / f"{subject}_ico{ico}-{ico_outer}_3_layer_bem-sol.fif"
forward_3_layer_file = (
    _forward_dir
    / f"{subject}_{cortex_spacing}_{simulation_cerebellum_subsampling}_3_layer_fwd.fif"
)
forward_dipole_file = (
    _forward_dir / f"{subject}_{cortex_spacing}_dipole_1_layer_fwd.fif"
)


def get_dipole_fit_results_file(subject: str = subject) -> Path:
    """Dipole fit results (list of PosRestrictedDipoleFitResult) of one subject.

    The subject defaults to the one set above; pass it to get another subject's file.
    """
    return (
        _base_dir / "dipole_fit" / subject / f"dipole_fit_results_{subject}_mag.joblib"
    )


dipole_fit_results_file = get_dipole_fit_results_file()
# Dipole fit results of all subjects (one row per subject and patch).
dipole_fit_df_file = (
    _base_dir / "dipole_fit" / "all_subjects_dipole_fit_results.parquet"
)
# Figures of the dipole fit results of all subjects.
dipole_fit_plots_dir = Path(__file__).parent / "plots" / "dipole_fit"

_inverse_dir = _base_dir / "inverse" / subject
noise_cov_file = _inverse_dir / f"{subject}_noise_cov.fif"
inverse_full_file = (
    _inverse_dir
    / f"{subject}_{cortex_spacing}_{inverse_cerebellum_subsampling}_1_layer_inv.fif"
)
inverse_dipole_file = (
    _inverse_dir / f"{subject}_{cortex_spacing}_dipole_1_layer_inv.fif"
)

_simulation_dir = _base_dir / "simulation" / subject / "poisson"
# Poisson disc simulation patches (list of mne.Label).
simulation_patches_file = _simulation_dir / f"{subject}_simulation_patches.joblib"
simulated_stc_dir = _simulation_dir / "stc"
simulated_evoked_file = _simulation_dir / f"{subject}_simulated_{nave}_ave.fif"
simulate_evoked_clean_file = _simulation_dir / f"{subject}_clean_{nave}_ave.fif"

_results_dir = _base_dir / "results" / subject / "poisson"
snr_file = _results_dir / f"{subject}_snr.csv"
_source_estimates_dir = _results_dir / "source_estimates"


def get_source_estimate_file(
    method: str, src_type: Literal["full", "dipole"], patch_idx: int
) -> Path:
    """Source estimate of one simulated patch for an inverse method and source space."""
    return (
        _source_estimates_dir
        / method
        / src_type
        / f"patch_{patch_idx}_{method}_{src_type}-stc.h5"
    )


def get_localization_results_file(
    method: str, src_type: Literal["full", "dipole"], subject: str = subject
) -> Path:
    """Localization results of all patches for an inverse method and source space.

    The subject defaults to the one set above; pass it to get another subject's file.
    """
    return (
        _base_dir
        / "results"
        / subject
        / "poisson"
        / f"{subject}_localization_results_{method}_{src_type}.parquet"
    )


# All subjects listed in subjects.txt
subjects_file = Path(__file__).parent / "subjects.txt"
# Subject labels in plots: S1, S2, ... in the order of subjects.txt.
subject_labels = {
    s: f"S{i}" for i, s in enumerate(subjects_file.read_text().split(), start=1)
}
# Subjects left out of the group analysis (e.g. ["sub-s01y1"]).
excluded_subjects: list[str] = []
# Localization results of all subjects, methods and source spaces in one file.
merged_localization_results_file = (
    _base_dir / "results" / "all_subjects_localization_results.parquet"
)
# Figures of the group analysis.
group_plots_dir = Path(__file__).parent / "plots" / "poisson_group"
# Figure illustrating the pipeline for one simulated patch of one subject.
pipeline_figure_plots_dir = Path(__file__).parent / "plots" / "pipeline_figure"
# Localization error used in the group analysis: "seed" (distance from the patch
# seed) or "patch" (distance from the nearest patch vertex).
error_metric = "seed"

TEXTWIDTH_CM = 14.2  # \the\textwidth = 404.02913pt
TEXTWIDTH_IN = 5.59


def set_plot_style():
    """Match thesis figures to the LaTeX document (Times-style font, 12pt body)."""
    import seaborn as sns

    sns.set_theme(
        style="whitegrid",
        context="paper",
        font_scale=1.15,
        rc={
            "font.family": "serif",
            "font.serif": ["TeX Gyre Termes", "STIXGeneral"],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
        },
    )


overwrite = False
