# %% Imports
import pandas as pd

import helpers
from config import (
    get_localization_results_file,
    merged_localization_results_file,
    methods,
    overwrite,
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
            df.insert(0, "src_type", src_type)
            df.insert(0, "method", method)
            df.insert(0, "subject", subject)
            results_list.append(df)

results_df = pd.concat(results_list, ignore_index=True)

# %% Save.
results_df.to_parquet(merged_localization_results_file, index=False)
print(
    f"Saved {len(results_df)} rows ({len(subjects)} subjects, {len(methods)} methods, "
    f"2 source spaces) to {merged_localization_results_file}"
)
