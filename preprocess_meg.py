# %% Imports
import json
import warnings

import mne

from config import (
    cleaned_rank_file,
    h_freq,
    ica_with_exclude_file,
    l_freq,
    notch_freqs,
    overwrite,
    raw_rest_cleaned_for_cov_file,
    raw_rest_cleaned_for_noise_file,
    raw_rest_file,
)


# %% Helper function to computer rank.
def estimate_meg_rank(raw) -> int:
    """Return the MEG rank, estimated two ways with MNE and cross-checked."""
    # Remove the mean from each channel to ensure that covariance and data-based rank
    # estimates agree.
    raw_meg = (
        raw.copy()
        .pick("meg", exclude="bads")
        .apply_function(lambda x: x - x.mean(), channel_wise=True)
    )

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Something went wrong in the data-driven estimation"
        )
        # Estimate rank from the data. The default tolerance counts the float32 rounding
        # noise of FIF files as rank, so use a relative tolerance instead.
        rank_data = mne.compute_rank(
            raw_meg,
            tol=1e-5,  # pyright: ignore[reportArgumentType]
            tol_kind="relative",
        )["meg"]

        # Estimate rank from the covariance, with MNE's default tolerance.
        cov = mne.compute_raw_covariance(raw_meg)
        rank_cov = mne.compute_rank(cov, info=raw_meg.info)["meg"]

    if rank_data != rank_cov:
        raise ValueError(
            f"Rank estimates disagree: data {rank_data}, covariance {rank_cov}."
        )
    return rank_data


# %% Load raw data and ICA.
raw = mne.io.read_raw(raw_rest_file, preload=True)
print(
    f"Loaded raw data with {len(raw.ch_names)} channels and {raw.n_times} time points."
)
ica = mne.preprocessing.read_ica(ica_with_exclude_file)
print(f"Loaded ICA with {ica.n_components_} components.")

# %% Apply filters.
raw = raw.filter(l_freq=l_freq, h_freq=h_freq, n_jobs=-1).notch_filter(
    freqs=notch_freqs
)

# %% Compute rank before ICA.
rank_before_ica_estimated = estimate_meg_rank(raw)
rank_before_ica_theoretical = mne.compute_rank(raw, rank="info")["meg"]

print(f"Rank before ICA (estimated): {rank_before_ica_estimated}")
print(f"Rank before ICA (theoretical, from info): {rank_before_ica_theoretical}")

# Choose the rank defensively as the minimum of the estimated and theoretical ranks.
rank_before_ica = min(rank_before_ica_estimated, rank_before_ica_theoretical)
print(f"Choosing minimum of estimated and theoretical: {rank_before_ica}")

# %% Apply ICA to remove artifacts.
ica.apply(raw)

# %% Plot cleaned data.
raw.plot()
_ = raw.compute_psd(fmax=130.0).plot()

# %% Compute rank after ICA by lowering it by the number of excluded components.

# Check that the estimated rank is lowered by the number of excluded ICA components.
estimated_rank = estimate_meg_rank(raw)
if estimated_rank != rank_before_ica_estimated - len(ica.exclude):
    raise ValueError(
        f"ICA did not lower the estimated rank by the number of excluded components: "
        f"{estimated_rank} != {rank_before_ica_estimated} - {len(ica.exclude)}"
    )

final_rank = rank_before_ica - len(ica.exclude)
print("Final rank after ICA:", final_rank)

# %% Split data to half.
# Other half is used to estimate noise covariance matrix for inverse model and the other to simulate resting state noise.
time_split = raw.times[-1] / 2
first_half = raw.copy().crop(tmin=0, tmax=time_split, include_tmax=False)
second_half = raw.copy().crop(tmin=time_split, tmax=None)

# %% Save cleaned data and rank information.
first_half.save(
    fname=raw_rest_cleaned_for_noise_file,
    overwrite=overwrite,
)
second_half.save(
    fname=raw_rest_cleaned_for_cov_file,
    overwrite=overwrite,
)

with open(cleaned_rank_file, "w") as f:
    json.dump(
        {
            "rank": {"meg": final_rank},  # MNE functions take rank in this format
            "rank_before_ica": {"meg": rank_before_ica},
            "ica_exclude": [int(x) for x in ica.exclude],
            "rank_before_ica_info": {"meg": rank_before_ica_theoretical},
            "rank_before_ica_estimated": {"meg": rank_before_ica_estimated},
        },
        f,
    )
