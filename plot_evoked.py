# %% Imports
import matplotlib.pyplot as plt
import mne

from config import TEXTWIDTH_IN, peak_time, set_plot_style, simulated_evoked_file

# %% Settings
# Simulated (Poisson) patch whose evoked response is plotted.
patch_idx = 714

set_plot_style()

# %% Plot the simulated evoked response (with noise) of the patch
evoked = mne.read_evokeds(simulated_evoked_file, condition=patch_idx)
assert isinstance(evoked, mne.Evoked)

# %%
fig, ax = plt.subplots(2, 1, figsize=(TEXTWIDTH_IN, TEXTWIDTH_IN / 1.618), layout="constrained", dpi=300
)

evoked.plot(
    axes=ax,
    time_unit="ms"
)

# %%
_ = evoked.plot_topomap(
    times=0.25,
    ch_type="grad",
)