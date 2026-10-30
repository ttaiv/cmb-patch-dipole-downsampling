# %% Imports
import pandas as pd

import helpers
from config import (
    get_localization_results_file,
    merged_localization_results_file,
    methods,
    overwrite,
    patch_set,
    subjects_file,
)

# %% Check outputs before any computation.
helpers.check_outputs_do_not_exist([merged_localization_results_file], overwrite)

# %% Read the results of every subject, method and source space.
subjects = subjects_file.read_text().split()

results_list = []
for subject in subjects:
    for method in methods:
        for src_type in ("full", "dipole"):
            df = pd.read_parquet(
                get_localization_results_file(method, src_type, subject)
            )
            # Rows are in patch order (see make_result_df.py).
            df.insert(0, "patch_idx", range(len(df)))
            df.insert(0, "src_type", src_type)
            df.insert(0, "method", method)
            df.insert(0, "subject", subject)
            results_list.append(df)

results_df = pd.concat(results_list, ignore_index=True)

# %% Each subject should have the same patches for each method and source space.
patches_per_group = results_df.groupby(["subject", "method", "src_type"])[
    "label_name"
].agg(tuple)
assert (patches_per_group.groupby("subject").nunique() == 1).all(), (
    "Patches differ between the result files of a subject."
)
# The CMB patches are the same for every subject, the Poisson patches are sampled
# separately for each subject.
if patch_set == "cmb":
    assert patches_per_group.nunique() == 1, "Patches differ between subjects."

# %% Save.
results_df.to_parquet(merged_localization_results_file, index=False)
print(
    f"Saved {len(results_df)} rows ({len(subjects)} subjects, {len(methods)} methods, "
    f"2 source spaces) to {merged_localization_results_file}"
)
