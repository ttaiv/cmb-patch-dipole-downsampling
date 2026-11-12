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
fig, ax = plt.subplots(
    2,
    3,
    figsize=(TEXTWIDTH_IN, TEXTWIDTH_IN / 1.618),
    layout="constrained",
    dpi=300,
)
ax = ax.flatten()

_ = evoked.plot(axes=[ax[0], ax[3]], time_unit="ms", show=False)

_ = evoked.plot_topomap(
    times=peak_time,
    ch_type="grad",
    time_unit="ms",
    axes=ax[1:3]
)
_ = evoked.plot_topomap(
    times=peak_time,
    ch_type="mag",
    time_unit="ms",
    axes=ax[4:6]
)
