# %% Imports
import json

import mne
import numpy as np

from config import (
    cleaned_rank_file,
    ica_file,
    overwrite,
    raw_rest_cleaned_for_cov_file,
    raw_rest_cleaned_for_noise_file,
    raw_rest_file,
)

# %% Set paramters.
notch_freqs = np.array([50.0, 100])
l_freq = 0.3
h_freq = 100.0

# %% Load data.
raw = mne.io.read_raw(raw_rest_file)

# %% Get original rank.
sss_rank = mne.compute_rank(
    raw,
    rank="info",
)["meg"]
print(f"Original rank: {sss_rank}")

# %% Notch filter.
raw = raw.load_data().notch_filter(freqs=notch_freqs)

# %% Fit ICA.
# Use 1 Hz high-pass here.
raw_ica = raw.copy().filter(l_freq=1.0, h_freq=h_freq)
ica = mne.preprocessing.ICA(
    rng=11,
    method="infomax",
)
ica.fit(raw_ica, picks="meg")
print(f"Explained variance: {ica.get_explained_variance_ratio(raw_ica)}")

# %% Select components to exclude.
eog_inds, eog_scores = ica.find_bads_eog(raw_ica, verbose=False)
print(f"Detected EOG components: {eog_inds}")

ecg_inds, ecg_scores = ica.find_bads_ecg(raw_ica, verbose=False)
print(f"Detected ECG components: {ecg_inds}")

# %% Check excluded components.
candidate_exclude = sorted(set(eog_inds + ecg_inds))
ica.plot_properties(raw_ica, picks=candidate_exclude)
ica.plot_sources(raw_ica, picks=candidate_exclude)

# %% Exclude them if all good.
ica.exclude = candidate_exclude

# %% Save ICA.
ica.save(
    fname=ica_file,
    overwrite=overwrite,
)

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
