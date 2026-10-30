# %% Imports
import matplotlib.pyplot as plt
import mne
import numpy as np
from tqdm import tqdm

import helpers
from config import (
    cmb_dir,
    forward_3_layer_file,
    nave,
    overwrite,
    patch_set,
    raw_rest_cleaned_for_noise_file,
    reject,
    simulate_evoked_clean_file,
    simulated_evoked_file,
    simulated_stc_dir,
    simulation_cerebellum_subsampling,
    simulation_patches_file,
    source_current_density,
    subject,
)

# %% Check outputs before any computation.
# The per-patch stc files are not checked, a rerun overwrites them.
helpers.check_outputs_do_not_exist(
    [simulated_evoked_file, simulate_evoked_clean_file], overwrite
)

# %% Create base waveform.
# Get info from the resting state raw file.
duration = 0.5  # seconds
info = mne.io.read_info(raw_rest_cleaned_for_noise_file)
sfreq = info["sfreq"]
tstep = 1.0 / sfreq
n_samples = int(duration * sfreq)
times = np.arange(n_samples) * tstep

peak_time = 0.250
width = 0.030  # ~60ms duration
waveform = np.exp(-0.5 * ((times - peak_time) / width) ** 2)

plt.plot(times, waveform)
plt.xlabel("Time (s)")
plt.title("Base Waveform")

# %% Make noise epochs from resting state data.
raw_rest = mne.io.read_raw(raw_rest_cleaned_for_noise_file).pick("meg")
noise_epochs = mne.make_fixed_length_epochs(
    raw=raw_rest, duration=duration, preload=True
)
noise_epochs.drop_bad(reject=reject)
assert len(noise_epochs) >= nave, (
    f"Not enough noise epochs: {len(noise_epochs)} < {nave}"
)
# (n_epochs, n_channels, n_times)
noise_pool = noise_epochs.get_data(copy=True)
assert noise_pool.shape[2] == n_samples, (
    f"Noise epochs have {noise_pool.shape[2]} samples, expected {n_samples}"
)

# %% Load data.
fwd_3_layer = mne.read_forward_solution(forward_3_layer_file)
# Ensure compatibility with noise epochs.
assert fwd_3_layer.ch_names == noise_epochs.ch_names

cerebellum_areas = helpers.calculate_source_areas(fwd_3_layer["src"][1])

# Patches to simulate, set by patch_set in config.py, on the dense cerebellum.
cerebellum_labels = helpers.load_simulation_patches(
    patch_set, cmb_dir, simulation_cerebellum_subsampling, simulation_patches_file
)
print(f"Simulating {len(cerebellum_labels)} {patch_set} patches.")

# %% Simulate stc and evoked responses.
rng = np.random.default_rng(seed=11)
sim_evokeds = []
clean_evokeds = []

for i, label in enumerate(tqdm(cerebellum_labels)):
    # Generate ground truth stc.
    stc_data, label_data = helpers.simulate_stc_data(
        fwd=fwd_3_layer,
        label=label,
        cerebellum_areas=cerebellum_areas,
        waveform=waveform,
        current_density=source_current_density,
    )
    stc_gt = mne.SourceEstimate(
        data=stc_data,
        vertices=[fwd_3_layer["src"][0]["vertno"], fwd_3_layer["src"][1]["vertno"]],
        tmin=0,
        tstep=tstep,
        subject=subject,
    )
    stc_fname = simulated_stc_dir / f"patch_{i}"
    np.save(stc_fname, label_data)

    # Project to sensor space to get evoked response.
    evoked_clean = mne.apply_forward(
        fwd=fwd_3_layer, stc=stc_gt, info=info, verbose=False
    )
    evoked_clean.comment = f"patch_{i}"
    # Security check on first iteration
    if i == 0 and evoked_clean.ch_names != noise_epochs.ch_names:
        raise ValueError("Channel names of evoked and noise epochs do not match!")

    # Add noise by randomly selecting noise epochs and applying random signs to them.
    noise_epoch_indices = rng.choice(len(noise_epochs), size=nave, replace=False)
    signs = rng.choice([-1.0, 1.0], size=nave, replace=True)
    noise_data = (
        noise_pool[noise_epoch_indices, :, :] * signs[:, np.newaxis, np.newaxis]
    )
    noise_evoked = noise_data.mean(axis=0)  # Average over epochs

    evoked_sim = evoked_clean.copy()
    evoked_sim.data += noise_evoked
    evoked_sim.nave = nave
    evoked_sim.comment = f"patch_{i}"

    sim_evokeds.append(evoked_sim)
    clean_evokeds.append(evoked_clean)

mne.write_evokeds(simulated_evoked_file, sim_evokeds, overwrite=overwrite)
mne.write_evokeds(simulate_evoked_clean_file, clean_evokeds, overwrite=overwrite)

# %%
