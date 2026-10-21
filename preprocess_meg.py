# %% Imports
import json

import mne

from config import (
    cleaned_rank_file,
    h_freq,
    ica_file,
    l_freq,
    notch_freqs,
    overwrite,
    raw_rest_cleaned_for_cov_file,
    raw_rest_cleaned_for_noise_file,
    raw_rest_file,
)

# %% Load data.
raw = mne.io.read_raw(raw_rest_file)

# %% Get original rank.
sss_rank = mne.compute_rank(
    raw,
    rank="info",
)["meg"]
print(f"Original rank: {sss_rank}")

# %% Clean raw with ICA and apply bandpass filter.
raw = raw.filter(l_freq=l_freq, h_freq=h_freq)
ica.apply(raw)

# %% Plot cleaned data.
raw.plot()
_ = raw.compute_psd(fmax=130.0).plot()

# %% Split data to half.
# Other half is used to estimate noise covariance matrix for inverse model and the other to simulate resting state noise.
time_split = raw.times[-1] / 2
first_half = raw.copy().crop(tmin=0, tmax=time_split, include_tmax=False)
second_half = raw.copy().crop(tmin=time_split, tmax=None)

# %% Save cleaned data.
first_half.save(
    fname=raw_rest_cleaned_for_noise_file,
    overwrite=overwrite,
)
second_half.save(
    fname=raw_rest_cleaned_for_cov_file,
    overwrite=overwrite,
)

# %% Save rank of cleaned data.
cleaned_rank = sss_rank - len(ica.exclude)

# Compare against rank deduced from empirical covariance matrix.
cov = mne.compute_raw_covariance(raw, method="empirical")
rank_from_cov = mne.compute_rank(cov, info=raw.info)

if cleaned_rank != rank_from_cov["meg"]:
    raise ValueError(
        f"Rank from cleaned data ({cleaned_rank}) does not match rank from covariance matrix ({rank_from_cov['meg']})!"
    )

print(f"Cleaned rank: {cleaned_rank}")
rank = {"meg": cleaned_rank}  # this can be passed for MNE functions

with open(cleaned_rank_file, "w") as f:
    json.dump(
        {
            "rank": rank,
            "sss_rank": sss_rank,
            "ica_exclude": [int(x) for x in ica.exclude],
        },
        f,
    )
