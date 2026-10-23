# %% Imports
import mne
from tqdm import tqdm

import helpers
from config import (
    get_source_estimate_file,
    inverse_dense_cerebellum_file,
    inverse_dipole_file,
    lambda2,
    methods,
    overwrite,
    simulated_evoked_file,
)

src_types = ("full", "dipole")

# %% Read simulated evoked responses.
simulated_evoked = mne.read_evokeds(simulated_evoked_file)
assert isinstance(simulated_evoked, list)

# %% Check outputs before any computation.
helpers.check_outputs_do_not_exist(
    [
        get_source_estimate_file(method, src_type, patch_idx)
        for patch_idx in range(len(simulated_evoked))
        for method in methods
        for src_type in src_types
    ],
    overwrite,
)

# %% Read inverse operators.
inv_full = mne.minimum_norm.read_inverse_operator(inverse_dense_cerebellum_file)
inv_dipole = mne.minimum_norm.read_inverse_operator(inverse_dipole_file)

# %% Source estimate with both inverse operators for each patch and method.
estimation_params = {
    "lambda2": lambda2,
    "pick_ori": None,  # take norm
    "verbose": False,
}
inverse_operators = dict(zip(src_types, (inv_full, inv_dipole)))
peak_time = 0.25

for patch_idx, evoked in enumerate(tqdm(simulated_evoked)):
    for method in methods:
        for src_type, inv in inverse_operators.items():
            estimate = mne.minimum_norm.apply_inverse(
                evoked, inverse_operator=inv, method=method, **estimation_params
            )
            assert isinstance(estimate, mne.SourceEstimate)
            # Crop to the peak time to save space.
            estimate = estimate.crop(tmin=peak_time, tmax=peak_time)

            fname = get_source_estimate_file(method, src_type, patch_idx)
            fname.parent.mkdir(parents=True, exist_ok=True)
            estimate.save(fname, ftype="h5", overwrite=overwrite, verbose=False)
