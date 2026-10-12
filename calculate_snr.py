# %% Imports
import json

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

from config import (
    cleaned_rank_file,
    noise_cov_file,  # the covariance the inverse methods use
    simulate_evoked_clean_file,
    simulated_evoked_file,
    snr_file,
)

peak_time = 0.25  # seconds


# %% Helper
def rms(x):
    return np.sqrt(np.mean(x**2))


# %% Load data.
evokeds_sim = mne.read_evokeds(simulated_evoked_file)
evokeds_clean = mne.read_evokeds(simulate_evoked_clean_file)
assert isinstance(evokeds_sim, list)
assert isinstance(evokeds_clean, list)

noise_cov = mne.read_cov(noise_cov_file)

assert len(evokeds_sim) == len(evokeds_clean), (
    f"{len(evokeds_sim)} noisy vs {len(evokeds_clean)} clean evokeds"
)
info = evokeds_clean[0].info

with open(cleaned_rank_file, "r") as f:
    rank = json.load(f)["rank"]

rank_total = sum(rank.values())
peak_idx = int(evokeds_clean[0].time_as_index(peak_time)[0])
print(f"Noise covariance rank: {rank} (total {rank_total}), peak index {peak_idx}")

# Per-channel noise standard deviation (single epoch) in evoked channel order,
# for the unwhitened per-sensor-type SNR.
cov_idx = [noise_cov.ch_names.index(ch) for ch in info.ch_names]
cov_var = noise_cov.data if noise_cov.data.ndim == 1 else np.diag(noise_cov.data)
noise_sd_single = np.sqrt(cov_var[cov_idx])
picks_mag = mne.pick_types(info, meg="mag")
picks_grad = mne.pick_types(info, meg="grad")


# %% Compute SNR and noise power per patch.
rows = []
for i, (evoked_sim, evoked_clean) in enumerate(zip(evokeds_sim, evokeds_clean)):
    # Alignment checks.
    assert evoked_sim.ch_names == evoked_clean.ch_names == info.ch_names
    assert np.allclose(evoked_sim.times, evoked_clean.times)
    if evoked_sim.comment and evoked_clean.comment:
        assert evoked_sim.comment == evoked_clean.comment, (
            evoked_sim.comment,
            evoked_clean.comment,
        )

    nave = evoked_sim.nave
    clean = evoked_clean.copy()
    clean.nave = nave  # whiten_evoked scales the covariance by 1/nave

    # Exact noise that was added in the simulation.
    noise = evoked_sim.copy()
    noise.data -= evoked_clean.data

    # Whitened signal and noise.
    s_w = mne.whiten_evoked(clean, noise_cov, rank=rank, verbose=False).data
    n_w = mne.whiten_evoked(noise, noise_cov, rank=rank, verbose=False).data

    # SNR at the peak (power; expected whitened noise power per dimension is 1).
    snr_power = np.sum(s_w[:, peak_idx] ** 2) / rank_total

    # Noise power check: ~1 if the actual noise matches the covariance.
    noise_power_peak = np.sum(n_w[:, peak_idx] ** 2) / rank_total
    noise_power_epoch = np.mean(np.sum(n_w**2, axis=0)) / rank_total

    # Unwhitened amplitude SNR per sensor type (for comparison with literature).
    noise_sd = noise_sd_single / np.sqrt(nave)
    snr_amp_mag = rms(evoked_clean.data[picks_mag, peak_idx]) / rms(noise_sd[picks_mag])
    snr_amp_grad = rms(evoked_clean.data[picks_grad, peak_idx]) / rms(
        noise_sd[picks_grad]
    )

    rows.append(
        {
            "patch": i,
            "comment": evoked_sim.comment,
            "snr_power": snr_power,
            "snr_amp": np.sqrt(snr_power),
            "snr_db": 10 * np.log10(snr_power),
            "noise_power_peak": noise_power_peak,
            "noise_power_epoch": noise_power_epoch,
            "snr_amp_mag": snr_amp_mag,
            "snr_amp_grad": snr_amp_grad,
        }
    )

df = pd.DataFrame(rows)
df.to_csv(snr_file, index=False)
print(f"Saved SNR table for {len(df)} patches to {snr_file}")

# %% Summary.
print("\nWhitened SNR at peak (dB):")
print(df["snr_db"].describe().round(2))

expected_sd = np.sqrt(2 / rank_total)  # sd of single-sample noise power
mean_peak = df["noise_power_peak"].mean()
mean_epoch = df["noise_power_epoch"].mean()
print(
    f"\nNoise power at peak: mean {mean_peak:.3f}, sd {df['noise_power_peak'].std():.3f} "
    f"(expected mean 1, sd ~{expected_sd:.3f})"
)
print(f"Noise power over epoch: mean {mean_epoch:.3f} (expected ~1)")

if not 0.8 <= mean_epoch <= 1.25:
    print(
        "WARNING: the added noise does not match the noise covariance "
        f"(ratio {mean_epoch:.2f}). Check that nave, preprocessing and the data "
        "used for the covariance match the noise epochs."
    )

# %% Plots.
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].hist(df["snr_db"], bins=30)
axes[0].set(xlabel="Whitened SNR at peak (dB)", ylabel="Patches", title="SNR per patch")

axes[1].hist(df["noise_power_peak"], bins=30, alpha=0.7, label="At peak")
axes[1].hist(df["noise_power_epoch"], bins=30, alpha=0.7, label="Epoch average")
axes[1].axvline(1, color="k", linestyle="--")
axes[1].set(xlabel="Whitened noise power", ylabel="Patches", title="Noise power check")
axes[1].legend()
fig.tight_layout()
plt.show()
