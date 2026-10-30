# %% Imports
from config import (
    cleaned_rank_file,
    dipole_fit_results_file,
    forward_1_layer_file,
    get_localization_results_file,
    get_source_estimate_file,
    inverse_src_file,
    methods,
    noise_cov_file,
    simulated_evoked_file,
    simulated_stc_dir,
    subject,
)

# %% Create the subject specific output directories.
# Use the parents of the output files so the directories follow config.py.
output_dirs = [
    inverse_src_file.parent,
    cleaned_rank_file.parent,
    forward_1_layer_file.parent,
    dipole_fit_results_file.parent,
    noise_cov_file.parent,
    simulated_evoked_file.parent,
    simulated_stc_dir,
    get_localization_results_file(methods[0], "full").parent,
]
output_dirs += [
    get_source_estimate_file(method, src_type, 0).parent
    for method in methods
    for src_type in ("full", "dipole")
]

for output_dir in output_dirs:
    status = "exists" if output_dir.exists() else "created"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"{status}: {output_dir}")

print(f"Output directories ready for {subject}.")
