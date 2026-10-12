# %% Imports
import mne
from tqdm import tqdm

from config import (
    inverse_dense_cerebellum_file,
    inverse_dipole_file,
    lambda2,
    method,
    simulated_evoked_file,
    source_estimates_dir,
)

# %% Read simulated evoked responses.
simulated_evoked = mne.read_evokeds(simulated_evoked_file)
assert isinstance(simulated_evoked, list)

# %% Read inverse operators.
inv_full = mne.minimum_norm.read_inverse_operator(inverse_dense_cerebellum_file)
inv_dipole = mne.minimum_norm.read_inverse_operator(inverse_dipole_file)

# %% Source estimate with both inverse operators for each patch.
estimation_params = {
    "lambda2": lambda2,
    "method": method,
    "pick_ori": None,  # take norm
    "verbose": False,
}
peak_time = 0.25

for patch_idx, evoked in enumerate(tqdm(simulated_evoked)):
    estimate_full = mne.minimum_norm.apply_inverse(
        evoked, inverse_operator=inv_full, **estimation_params
    )
    assert isinstance(estimate_full, mne.SourceEstimate)
    # Crop to the peak time to save space.
    estimate_full = estimate_full.crop(tmin=peak_time, tmax=peak_time)

    estimate_dipole = mne.minimum_norm.apply_inverse(
        evoked, inverse_operator=inv_dipole, **estimation_params
    )
    assert isinstance(estimate_dipole, mne.SourceEstimate)
    estimate_dipole = estimate_dipole.crop(tmin=peak_time, tmax=peak_time)

    # Save estimates.
    estimate_full.save(
        source_estimates_dir / method / "full" / f"patch_{patch_idx}_{method}_full",
        ftype="h5",
        verbose=False,
    )
    estimate_dipole.save(
        source_estimates_dir / method / "dipole" / f"patch_{patch_idx}_{method}_dipole",
        ftype="h5",
        verbose=False,
    )
